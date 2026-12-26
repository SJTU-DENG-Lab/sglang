"""Block Buffer JointThreshold algorithm entry point.

Supports both fixed-window Block Buffer execution (``buffer_size`` slots per
request) and variable per-request runnable block counts for block-chunk (PP)
scheduling.
"""

from __future__ import annotations

import torch

from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.block_buffer_torch import (
    block_buffer_joint_threshold_step_torch,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner


def apply_clover_penalties_to_slot_logits(
    logits_fp32: torch.Tensor,  # [slots * block_size, vocab]
    *,
    input_ids_1d: torch.Tensor,
    slot_counts: list[int],
    algo_states: list,
    block_size: int,
    mask_id: int,
    default_presence_penalty: float = 0.0,
    default_frequency_penalty: float = 0.0,
    default_repetition_penalty: float = 1.0,
    default_length_penalty: float = 0.0,
    default_length_penalty_start: int = 8192,
    default_length_penalty_window: int = 8192,
    default_think_end_bias: float = 0.0,
    default_think_end_start: int = 4096,
    default_think_end_window: int = 4096,
    default_think_end_token_id: int | None = None,
    default_stop_token_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """Apply official CloverPenaltyState controls in FP32 before sampling/confidence.

    Operation order and FP32 rounding boundaries mirror ``sampling_clover_moe.py``:
    1. ``frequency_penalty``: ``logits -= counts * frequency_penalty``
    2. ``presence_penalty``: ``logits[:, seen] -= presence_penalty``
    3. ``repetition_penalty``: ``where(v < 0, v * rep, v / rep)``
    4. ``dllm_length_penalty``: linear ramp on ``stop_token_ids`` from
       ``start`` over ``window`` based on committed response position.
    5. ``dllm_think_end_bias``: linear ramp on ``think_end_token_id`` until that
       token is committed or currently visible (unmasked) in the active block.
    """
    vocab_size = logits_fp32.shape[-1]
    device = logits_fp32.device
    slot_off = 0
    for req_idx, num_slots in enumerate(slot_counts):
        carried = (
            algo_states[req_idx]
            if req_idx < len(algo_states) and isinstance(algo_states[req_idx], dict)
            else None
        )
        t0 = slot_off * block_size
        t1 = (slot_off + num_slots) * block_size
        slot_off += num_slots

        sp_pres = (
            carried.get("presence_penalty") if carried is not None else None
        )
        sp_freq = (
            carried.get("frequency_penalty") if carried is not None else None
        )
        sp_rep = (
            carried.get("repetition_penalty") if carried is not None else None
        )
        pres_pen = (
            float(sp_pres)
            if sp_pres is not None and float(sp_pres) != 0.0
            else default_presence_penalty
        )
        freq_pen = (
            float(sp_freq)
            if sp_freq is not None and float(sp_freq) != 0.0
            else default_frequency_penalty
        )
        rep_pen = (
            float(sp_rep)
            if sp_rep is not None and float(sp_rep) != 1.0
            else default_repetition_penalty
        )
        len_pen = default_length_penalty
        think_bias = default_think_end_bias
        if (
            pres_pen == 0.0
            and freq_pen == 0.0
            and rep_pen == 1.0
            and len_pen == 0.0
            and think_bias == 0.0
        ):
            continue

        committed_ids = (
            carried.get("committed_token_ids") if carried is not None else None
        )
        committed_len = (
            int(carried.get("committed_length", len(committed_ids) if committed_ids else 0))
            if carried is not None
            else 0
        )
        req_logits = logits_fp32[t0:t1]
        if req_logits.shape[0] == 0:
            continue
        close_seen = False

        if committed_ids:
            has_freq_pres_rep = (
                freq_pen != 0.0 or pres_pen != 0.0 or rep_pen != 1.0
            )
            need_close_seen = (
                think_bias != 0.0
                and default_think_end_token_id is not None
                and 0 <= default_think_end_token_id < vocab_size
            )
            if has_freq_pres_rep or need_close_seen:
                ids_t = torch.tensor(committed_ids, dtype=torch.long, device=device)
                ids_t = ids_t[(ids_t >= 0) & (ids_t < vocab_size)]
                if ids_t.numel() > 0:
                    if need_close_seen:
                        if isinstance(committed_ids, (list, tuple, set)):
                            close_seen = default_think_end_token_id in committed_ids
                        else:
                            close_seen = bool(
                                (ids_t == default_think_end_token_id).any().item()
                            )
                    if has_freq_pres_rep:
                        use_triton_penalty = (
                            req_logits.is_cuda
                            and req_logits.dtype == torch.float32
                            and req_logits.ndim == 2
                            and vocab_size > 0
                            and req_logits.stride(1) == 1
                        )
                        if use_triton_penalty:
                            from sglang.kernels.ops.sampling.clover_penalty import (
                                clover_penalty,
                            )

                            additive = None
                            if freq_pen != 0.0 or pres_pen != 0.0:
                                additive = torch.zeros(
                                    (vocab_size,),
                                    dtype=torch.float32,
                                    device=device,
                                )
                                if freq_pen != 0.0:
                                    counts = torch.bincount(
                                        ids_t, minlength=vocab_size
                                    )
                                    additive.sub_(counts.float() * freq_pen)
                                    if pres_pen != 0.0:
                                        additive.sub_(
                                            (counts > 0).float() * pres_pen
                                        )
                                else:
                                    additive.index_fill_(0, ids_t, -pres_pen)
                            scaling = None
                            if rep_pen != 1.0:
                                scaling = torch.ones(
                                    (vocab_size,),
                                    dtype=torch.float32,
                                    device=device,
                                )
                                scaling.index_fill_(0, ids_t, float(rep_pen))
                            for row_start in range(0, req_logits.shape[0], 128):
                                clover_penalty(
                                    req_logits[row_start : row_start + 128],
                                    additive,
                                    scaling,
                                )
                        else:
                            if freq_pen != 0.0:
                                uniq, cnts = ids_t.unique(return_counts=True)
                                req_logits[:, uniq] -= cnts.float() * freq_pen
                            else:
                                uniq = ids_t.unique()
                            if pres_pen != 0.0:
                                req_logits[:, uniq] -= pres_pen
                            if rep_pen != 1.0:
                                vals = req_logits[:, uniq]
                                req_logits[:, uniq] = torch.where(
                                    vals < 0,
                                    vals * rep_pen,
                                    vals / rep_pen,
                                )

        if len_pen != 0.0 or think_bias != 0.0:
            # Position 1-indexed after committed response tokens, matching HF CloverPenaltyState.
            positions = committed_len + torch.arange(
                1, t1 - t0 + 1, device=device, dtype=torch.float32
            )
            if len_pen != 0.0:
                raw_stops = (
                    carried.get("stop_token_ids") if carried is not None else None
                ) or default_stop_token_ids
                stop_ids = sorted(
                    {int(i) for i in raw_stops if 0 <= int(i) < vocab_size}
                )
                if stop_ids and default_length_penalty_window > 0:
                    ramp_len = (
                        (positions - float(default_length_penalty_start))
                        / float(default_length_penalty_window)
                    ).clamp(0.0, 1.0) * len_pen
                    req_logits[:, stop_ids] += ramp_len[:, None]

            if (
                think_bias != 0.0
                and default_think_end_token_id is not None
                and 0 <= default_think_end_token_id < vocab_size
                and default_think_end_window > 0
                and not close_seen
            ):
                close_id = default_think_end_token_id
                req_ids = input_ids_1d[t0:t1].view(num_slots, block_size)
                # Per-slot check: disable bias on any slot where </think> is already visible.
                visible_close_per_slot = (
                    (req_ids != mask_id) & (req_ids == close_id)
                ).any(dim=1)
                enabled_tok = (~visible_close_per_slot).repeat_interleave(block_size)
                ramp_think = (
                    (positions - float(default_think_end_start))
                    / float(default_think_end_window)
                ).clamp(0.0, 1.0) * think_bias
                req_logits[:, close_id] += enabled_tok.to(ramp_think.dtype) * ramp_think
    return logits_fp32


class BlockBufferJointThreshold(DllmAlgorithm):
    """JointThreshold over per-request Block Buffer slots."""

    requires_separate_context_encoding = False
    uses_per_req_state = True

    @classmethod
    def validate_request(cls, req) -> str | None:
        # BlockBufferJointThreshold natively supports presence, frequency, and
        # repetition penalties over committed response tokens.
        sp = getattr(req, "sampling_params", None)
        if sp is not None and getattr(sp, "min_new_tokens", 0) > 0:
            return "BlockBuffer dLLM does not support min_new_tokens > 0."
        return None

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        if not config.block_buffer_enabled:
            raise ValueError(
                "BlockBufferJointThreshold requires --dllm-block-buffer-size > 0"
            )
        self.buffer_size = config.block_buffer_size
        self.threshold = config.algorithm_config.get("threshold", 0.5)
        self.edit_threshold = config.algorithm_config.get("edit_threshold", 0.0)
        self.max_post_edit_steps = config.algorithm_config.get(
            "max_post_edit_steps", 16
        )
        self.penalty_lambda = config.algorithm_config.get("penalty_lambda", 0.0)
        self.presence_penalty = float(
            config.algorithm_config.get("presence_penalty", 0.0)
        )
        self.frequency_penalty = float(
            config.algorithm_config.get("frequency_penalty", 0.0)
        )
        self.repetition_penalty = float(
            config.algorithm_config.get("repetition_penalty", 1.0)
        )
        self.dllm_length_penalty = float(
            config.algorithm_config.get("dllm_length_penalty", 0.0)
        )
        self.dllm_length_penalty_start = int(
            config.algorithm_config.get("dllm_length_penalty_start", 8192)
        )
        self.dllm_length_penalty_window = int(
            config.algorithm_config.get("dllm_length_penalty_window", 8192)
        )
        self.dllm_think_end_bias = float(
            config.algorithm_config.get("dllm_think_end_bias", 0.0)
        )
        self.dllm_think_end_start = int(
            config.algorithm_config.get("dllm_think_end_start", 4096)
        )
        self.dllm_think_end_window = int(
            config.algorithm_config.get("dllm_think_end_window", 4096)
        )
        raw_think_id = config.algorithm_config.get("dllm_think_end_token_id", None)
        self.dllm_think_end_token_id = (
            int(raw_think_id) if raw_think_id is not None else None
        )
        raw_stops = config.algorithm_config.get("stop_token_ids", ())
        self.stop_token_ids = tuple(int(i) for i in raw_stops) if raw_stops else ()
        self.do_sample = bool(config.algorithm_config.get("do_sample", False))
        self.default_temperature = float(
            config.algorithm_config.get("temperature", 0.0)
        )
        self.default_top_p = float(config.algorithm_config.get("top_p", 1.0))
        raw_top_k = config.algorithm_config.get("top_k", -1)
        self.default_top_k = int(raw_top_k) if raw_top_k is not None else -1

    def max_steps(self, block_size: int) -> int:
        return block_size + self.max_post_edit_steps + 1

    def _slot_counts(self, forward_batch: ForwardBatch) -> list[int]:
        if forward_batch.extend_seq_lens_cpu is not None:
            return [
                int(q_len) // self.block_size
                for q_len in forward_batch.extend_seq_lens_cpu
            ]
        return [self.buffer_size] * forward_batch.batch_size

    def _build_active_mask(
        self,
        forward_batch: ForwardBatch,
        slot_counts: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        total_slots = sum(slot_counts)
        active_blocks = getattr(forward_batch, "dllm_active_blocks", None)
        if active_blocks is not None:
            active_mask = torch.zeros(total_slots, dtype=torch.bool, device=device)
            offset = 0
            for num_slots, active in zip(slot_counts, active_blocks):
                for slot in active:
                    idx = int(slot)
                    if 0 <= idx < num_slots:
                        active_mask[offset + idx] = True
                offset += num_slots
            return active_mask

        active_mask = torch.ones(total_slots, dtype=torch.bool, device=device)
        dummy_blocks = forward_batch.dllm_dummy_blocks or [()] * len(slot_counts)
        offset = 0
        for num_slots, dummy in zip(slot_counts, dummy_blocks):
            for slot in dummy:
                idx = int(slot)
                if 0 <= idx < num_slots:
                    active_mask[offset + idx] = False
            offset += num_slots
        return active_mask

    def _pack_slot_states(
        self,
        algo_states,
        slot_counts: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        finished_parts: list[torch.Tensor] = []
        steps_parts: list[torch.Tensor] = []
        for req_idx, num_slots in enumerate(slot_counts):
            carried = (
                algo_states[req_idx]
                if isinstance(algo_states, list)
                and req_idx < len(algo_states)
                and isinstance(algo_states[req_idx], dict)
                else None
            )
            if carried is not None:
                fin = carried["finished"].to(device=device, dtype=torch.bool)
                steps = carried["post_edit_steps"].to(device=device, dtype=torch.int32)
                if fin.numel() < num_slots:
                    pad = num_slots - fin.numel()
                    fin = torch.cat(
                        [fin, torch.zeros(pad, dtype=torch.bool, device=device)]
                    )
                    steps = torch.cat(
                        [steps, torch.zeros(pad, dtype=torch.int32, device=device)]
                    )
                else:
                    fin = fin[:num_slots]
                    steps = steps[:num_slots]
            else:
                fin = torch.zeros(num_slots, dtype=torch.bool, device=device)
                steps = torch.zeros(num_slots, dtype=torch.int32, device=device)
            finished_parts.append(fin)
            steps_parts.append(steps)
        return torch.cat(finished_parts, dim=0), torch.cat(steps_parts, dim=0)

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states=None,
        pp_proxy_tensors=None,
    ):
        if getattr(forward_batch, "dllm_is_pure_prefill", False):
            out = model_runner.forward(
                forward_batch, pp_proxy_tensors=pp_proxy_tensors
            )
            accept_lens = (
                [int(x) for x in forward_batch.extend_seq_lens_cpu]
                if self.fdfo and forward_batch.extend_seq_lens_cpu is not None
                else None
            )
            return out.logits_output, [], accept_lens, None, out.can_run_graph

        out = model_runner.forward(
            forward_batch, pp_proxy_tensors=pp_proxy_tensors
        )
        full_logits = out.logits_output.full_logits
        block_size = self.block_size
        input_ids = forward_batch.input_ids.clone()
        device = input_ids.device

        slot_counts = self._slot_counts(forward_batch)
        total_slots = sum(slot_counts)

        if forward_batch.dllm_prompt_mask is not None:
            prompt_masks = forward_batch.dllm_prompt_mask.view(total_slots, block_size)
        else:
            prompt_masks = input_ids.view(total_slots, block_size) != self.mask_id

        active_mask = self._build_active_mask(forward_batch, slot_counts, device)
        if isinstance(algo_states, dict):
            finished = algo_states["finished"].to(device=device, dtype=torch.bool)
            post_edit_steps = algo_states["post_edit_steps"].to(
                device=device, dtype=torch.int32
            )
        else:
            finished, post_edit_steps = self._pack_slot_states(
                algo_states, slot_counts, device
            )

        logits_2d = full_logits.view(total_slots * block_size, -1)
        has_any_penalty = (
            self.presence_penalty != 0.0
            or self.frequency_penalty != 0.0
            or self.repetition_penalty != 1.0
            or self.dllm_length_penalty != 0.0
            or self.dllm_think_end_bias != 0.0
            or (
                isinstance(algo_states, list)
                and any(
                    isinstance(st, dict)
                    and (
                        float(st.get("presence_penalty", 0.0) or 0.0) != 0.0
                        or float(st.get("frequency_penalty", 0.0) or 0.0) != 0.0
                        or float(st.get("repetition_penalty", 1.0) or 1.0) != 1.0
                    )
                    for st in algo_states
                )
            )
        )
        if has_any_penalty and isinstance(algo_states, list):
            logits_2d = apply_clover_penalties_to_slot_logits(
                logits_2d.float(),
                input_ids_1d=input_ids.view(-1),
                slot_counts=slot_counts,
                algo_states=algo_states,
                block_size=block_size,
                mask_id=self.mask_id,
                default_presence_penalty=self.presence_penalty,
                default_frequency_penalty=self.frequency_penalty,
                default_repetition_penalty=self.repetition_penalty,
                default_length_penalty=self.dllm_length_penalty,
                default_length_penalty_start=self.dllm_length_penalty_start,
                default_length_penalty_window=self.dllm_length_penalty_window,
                default_think_end_bias=self.dllm_think_end_bias,
                default_think_end_start=self.dllm_think_end_start,
                default_think_end_window=self.dllm_think_end_window,
                default_think_end_token_id=self.dllm_think_end_token_id,
                default_stop_token_ids=self.stop_token_ids,
            )

        slot_temps: list[float] | None = None
        slot_top_ps: list[float] | None = None
        slot_top_ks: list[int] | None = None
        if isinstance(algo_states, list) or self.default_temperature > 0.0:
            temps: list[float] = []
            tps: list[float] = []
            tks: list[int] = []
            any_stochastic = False
            for req_idx, num_slots in enumerate(slot_counts):
                carried = (
                    algo_states[req_idx]
                    if isinstance(algo_states, list)
                    and req_idx < len(algo_states)
                    and isinstance(algo_states[req_idx], dict)
                    else None
                )
                req_t = (
                    carried.get("temperature") if carried is not None else None
                )
                req_p = carried.get("top_p") if carried is not None else None
                p_val = float(req_p) if req_p is not None else self.default_top_p
                req_k = carried.get("top_k") if carried is not None else None
                k_val = int(req_k) if req_k is not None else self.default_top_k
                if req_t is not None:
                    raw_t = float(req_t)
                    # SGLang SamplingParams defaults to (temperature=1.0, top_p=1.0,
                    # top_k=-1) even when the caller omitted sampling controls. Keep
                    # greedy decoding unless do_sample=True or the request passed
                    # explicit non-default sampling parameters.
                    is_unmodified_default = (
                        not self.do_sample
                        and raw_t == 1.0
                        and p_val >= 1.0
                        and (k_val <= 0 or k_val >= 1_000_000)
                    )
                    t_val = 0.0 if is_unmodified_default else raw_t
                else:
                    t_val = self.default_temperature if self.do_sample else 0.0
                if t_val > 0.0:
                    any_stochastic = True
                temps.extend([t_val] * num_slots)
                tps.extend([p_val] * num_slots)
                tks.extend([k_val] * num_slots)
            if any_stochastic:
                slot_temps, slot_top_ps, slot_top_ks = temps, tps, tks

        updated_ids, finished_out, post_edit_steps = (
            block_buffer_joint_threshold_step_torch(
                input_ids=input_ids.view(-1),
                full_logits=logits_2d,
                prompt_masks=prompt_masks,
                finished=finished,
                post_edit_steps=post_edit_steps,
                active_mask=active_mask,
                mask_id=self.mask_id,
                block_size=block_size,
                threshold=self.threshold,
                edit_threshold=self.edit_threshold,
                max_post_edit_steps=self.max_post_edit_steps,
                penalty_lambda=self.penalty_lambda,
                temperatures=slot_temps,
                top_ps=slot_top_ps,
                top_ks=slot_top_ks,
            )
        )

        updated_cpu = updated_ids.cpu().tolist()
        finished_cpu = finished_out.cpu().tolist()
        next_token_ids: list[list[int]] = []
        new_states: list[dict] = []
        slot_offset = 0
        for num_slots in slot_counts:
            tok_start = slot_offset * block_size
            tok_end = (slot_offset + num_slots) * block_size
            next_token_ids.append(updated_cpu[tok_start:tok_end])
            sl = slice(slot_offset, slot_offset + num_slots)
            new_states.append(
                {
                    "finished": finished_out[sl],
                    "finished_cpu": finished_cpu[sl],
                    "post_edit_steps": post_edit_steps[sl],
                    "active_mask": active_mask[sl],
                }
            )
            slot_offset += num_slots

        accept_lens = [0] * len(slot_counts)
        return out.logits_output, next_token_ids, accept_lens, new_states, out.can_run_graph


Algorithm = BlockBufferJointThreshold

__all__ = ["BlockBufferJointThreshold"]
