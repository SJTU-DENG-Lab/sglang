# SPDX-License-Identifier: Apache-2.0
"""Online cost-aware (k, d) prefill-chunking and piggybacking scheduler for dLLM PP.

Implements the system-state-aware scheduling policy for Multi-Block Diffusion LLMs
under Block-Granular Pipeline Parallelism:

1. Maintains an online EWMA latency model:
       T_step(k_prefill, d_decode) = alpha + beta_p * k_prefill + beta_d * d_decode
   updated from measured step timings (on PP=1 or broadcast from PP stage 0).
2. Chooses between three regimes based on pipeline saturation and queue pressure:
   - ``IDLE_CHUNKED_PREFILL``: pipeline stages are underutilized; issue large
     PP-chunked prefill waves using the block-causal Triton kernel.
   - ``PIGGYBACK_GRAPH``: decode waves are active across PP stages; slice incoming
     prefill into ``k`` blocks that piggyback into the active CUDA Graph bucket
     ``M * B`` alongside ``d`` decode blocks so neither prefill nor decode stalls.
   - ``EXCLUSIVE_PREFILL``: high prefill backlog with sufficient pipeline headroom;
     temporarily break out of decode CUDA Graph for high-throughput chunked prefill.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class ScheduleRegime(str, Enum):
    DECODE_ONLY = "decode_only"
    IDLE_CHUNKED_PREFILL = "idle_chunked_prefill"
    PIGGYBACK_GRAPH = "piggyback_graph"
    EXCLUSIVE_PREFILL = "exclusive_prefill"


@dataclass(frozen=True)
class ScheduleDecision:
    regime: ScheduleRegime
    prefill_blocks: int
    decode_blocks: int
    target_graph_blocks: int
    use_cuda_graph: bool
    predicted_step_ms: float


class OnlineCostAwareScheduler:
    """Online EWMA cost-model scheduler for joint (k_prefill, d_decode) block selection."""

    def __init__(
        self,
        *,
        pp_size: int = 1,
        block_size: int = 32,
        graph_block_buckets: Sequence[int] = (1, 2, 4, 8, 16, 32),
        target_step_ms: float = 15.0,
        min_prefill_blocks: int = 1,
        max_prefill_blocks: int = 16,
        ewma_alpha: float = 0.2,
        init_alpha_ms: float = 2.0,
        init_beta_prefill_ms: float = 0.8,
        init_beta_decode_ms: float = 0.9,
    ) -> None:
        if pp_size <= 0:
            raise ValueError(f"pp_size must be positive, got {pp_size}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.pp_size = int(pp_size)
        self.block_size = int(block_size)
        self.graph_block_buckets = tuple(sorted({int(b) for b in graph_block_buckets if b > 0}))
        if not self.graph_block_buckets:
            self.graph_block_buckets = (1, 2, 4, 8, 16)
        self.target_step_ms = float(target_step_ms)
        self.min_prefill_blocks = int(min_prefill_blocks)
        self.max_prefill_blocks = int(max_prefill_blocks)
        self.ewma_alpha = float(ewma_alpha)

        # Online linear latency model parameters (ms per stage step)
        self.alpha_ms = float(init_alpha_ms)
        self.beta_prefill_ms = float(init_beta_prefill_ms)
        self.beta_decode_ms = float(init_beta_decode_ms)
        self.num_observations = 0

    def predict_ms(self, prefill_blocks: int, decode_blocks: int) -> float:
        return (
            self.alpha_ms
            + self.beta_prefill_ms * max(0, prefill_blocks)
            + self.beta_decode_ms * max(0, decode_blocks)
        )

    def observe(
        self,
        *,
        prefill_blocks: int,
        decode_blocks: int,
        observed_ms: float,
    ) -> None:
        """Update online EWMA cost parameters from one measured forward step."""
        if observed_ms <= 0.0:
            return
        p = max(0, int(prefill_blocks))
        d = max(0, int(decode_blocks))
        pred = self.predict_ms(p, d)
        err = float(observed_ms) - pred
        # Normalized LMS / EWMA update for stable convergence without matrix inversion.
        denom = 1.0 + float(p * p + d * d)
        step = self.ewma_alpha * err / denom
        self.alpha_ms = max(0.1, self.alpha_ms + step)
        if p > 0:
            self.beta_prefill_ms = max(0.05, self.beta_prefill_ms + step * p)
        if d > 0:
            self.beta_decode_ms = max(0.05, self.beta_decode_ms + step * d)
        self.num_observations += 1

    def _fit_graph_bucket(self, total_blocks: int) -> int:
        for bucket in self.graph_block_buckets:
            if bucket >= total_blocks:
                return bucket
        return self.graph_block_buckets[-1]

    def plan(
        self,
        *,
        waiting_prefill_blocks: int,
        runnable_decode_blocks: int,
        busy_pp_stages: int = 0,
        allow_piggyback: bool = True,
    ) -> ScheduleDecision:
        """Select (k_prefill, d_decode) and execution regime for the next micro-batch."""
        w_p = max(0, int(waiting_prefill_blocks))
        r_d = max(0, int(runnable_decode_blocks))
        max_graph_blocks = self.graph_block_buckets[-1]

        # Regime 1: Pure decode wave -> stay inside fixed-shape M*B CUDA Graph.
        if w_p == 0:
            d_sel = min(r_d, max_graph_blocks)
            bucket = self._fit_graph_bucket(max(1, d_sel)) if d_sel > 0 else 0
            return ScheduleDecision(
                regime=ScheduleRegime.DECODE_ONLY,
                prefill_blocks=0,
                decode_blocks=d_sel,
                target_graph_blocks=bucket,
                use_cuda_graph=d_sel > 0,
                predicted_step_ms=self.predict_ms(0, d_sel),
            )

        # Regime 2: Pipeline has idle bubbles / no active decode -> PP chunked prefill.
        if r_d == 0 or busy_pp_stages < max(1, self.pp_size // 2):
            budget_p = int(
                max(
                    self.min_prefill_blocks,
                    (self.target_step_ms - self.alpha_ms) / max(self.beta_prefill_ms, 1e-3),
                )
            )
            k = max(self.min_prefill_blocks, min(w_p, self.max_prefill_blocks, budget_p))
            # Piggyback any ready decode blocks if headroom remains under target_step_ms.
            rem_ms = self.target_step_ms - self.predict_ms(k, 0)
            d_sel = 0
            if allow_piggyback and r_d > 0 and rem_ms >= self.beta_decode_ms:
                d_sel = min(r_d, int(rem_ms / max(self.beta_decode_ms, 1e-3)))
            total = k + d_sel
            fits_graph = total <= max_graph_blocks and total in self.graph_block_buckets
            return ScheduleDecision(
                regime=ScheduleRegime.IDLE_CHUNKED_PREFILL,
                prefill_blocks=k,
                decode_blocks=d_sel,
                target_graph_blocks=self._fit_graph_bucket(total) if fits_graph else 0,
                use_cuda_graph=fits_graph,
                predicted_step_ms=self.predict_ms(k, d_sel),
            )

        # Regime 3: Decode is saturating PP stages and a new prefill arrived.
        # Try stall-free piggybacking inside a fixed CUDA Graph bucket first.
        d_sel = min(r_d, max_graph_blocks)
        if allow_piggyback:
            # Find the smallest graph bucket >= d_sel + 1 that stays near target_step_ms.
            best_k = 0
            best_bucket = 0
            for bucket in self.graph_block_buckets:
                if bucket <= d_sel:
                    continue
                k_cand = min(w_p, bucket - d_sel, self.max_prefill_blocks)
                if k_cand <= 0:
                    continue
                if self.predict_ms(k_cand, d_sel) <= self.target_step_ms * 1.25:
                    best_k = k_cand
                    best_bucket = bucket
                    break
            if best_k > 0:
                return ScheduleDecision(
                    regime=ScheduleRegime.PIGGYBACK_GRAPH,
                    prefill_blocks=best_k,
                    decode_blocks=d_sel,
                    target_graph_blocks=best_bucket,
                    use_cuda_graph=True,
                    predicted_step_ms=self.predict_ms(best_k, d_sel),
                )

        # Regime 4: Prefill backlog cannot fit inside decode graph bucket ->
        # unwrap CUDA Graph for one bounded chunked prefill while piggybacking
        # minimal decode progress to prevent decode starvation.
        budget_p = int(
            max(
                self.min_prefill_blocks,
                (self.target_step_ms - self.alpha_ms) / max(self.beta_prefill_ms, 1e-3),
            )
        )
        k = max(self.min_prefill_blocks, min(w_p, self.max_prefill_blocks, budget_p))
        d_piggy = min(r_d, max(1, d_sel // 2)) if allow_piggyback else 0
        return ScheduleDecision(
            regime=ScheduleRegime.EXCLUSIVE_PREFILL,
            prefill_blocks=k,
            decode_blocks=d_piggy,
            target_graph_blocks=0,
            use_cuda_graph=False,
            predicted_step_ms=self.predict_ms(k, d_piggy),
        )


__all__ = [
    "OnlineCostAwareScheduler",
    "ScheduleDecision",
    "ScheduleRegime",
]
