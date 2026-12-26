# SPDX-License-Identifier: Apache-2.0
"""Draft state and preview/verify metadata for Clover."""

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType


class CloverDraftInput(DFlashDraftInputV2):
    def __post_init__(self):
        super().__post_init__()
        self.spec_input_type = SpecInputType.CLOVER_DRAFT

    @classmethod
    def from_tokens(cls, bonus_tokens, new_seq_lens):
        device = bonus_tokens.device
        bs = bonus_tokens.numel()
        return cls(
            topk_p=torch.empty((bs, 0), device=device),
            topk_index=torch.empty((bs, 0), device=device, dtype=torch.int64),
            bonus_tokens=bonus_tokens.clone(),
            new_seq_lens=new_seq_lens.clone(),
            hidden_states=torch.empty((bs, 0), device=device),
        )

    def merge_batch(self, spec_info: "CloverDraftInput"):
        # Ensure nxt_kv_lens_cpu stays consistent if a freshly created prefill
        # draft input (nxt_kv_lens_cpu=None) merges into a running batch.
        if self.nxt_kv_lens_cpu is None or spec_info.nxt_kv_lens_cpu is None:
            self.nxt_kv_lens_cpu = None
            self.nxt_kv_lens_sum = None
            spec_info.nxt_kv_lens_cpu = None
            spec_info.nxt_kv_lens_sum = None
        super().merge_batch(spec_info)


class CloverVerifyRelayInput(SpecInput):
    """Relayed Phase-1 Clover preview candidates carried from Draft to Verify under PP > 1.

    Sits on ``ScheduleBatch.spec_info`` between Pass 1 (CLOVER_DRAFT) and Pass 2
    (CLOVER_VERIFY) so every PP stage verifies the exact same ``[bs, width]``
    candidates and reuses the single round's KV headroom and Mamba decode
    tracking plan without double-allocating KV slots or double-claiming track
    slots.
    """

    def __init__(
        self,
        rids: list[str],
        candidates: torch.Tensor,
        decode_tracking=None,
    ):
        super().__init__(SpecInputType.PP_SPEC_RELAY)
        self.rids = list(rids)
        # [bs, width] int64 candidates; column 0 is the committed bonus token.
        self.candidates = candidates
        self.decode_tracking = decode_tracking
        self.num_tokens_per_req = 1
        self.num_tokens_for_logprob_per_req = 1

    @property
    def bonus_tokens(self) -> torch.Tensor:
        return self.candidates[:, 0]

    def prepare_for_decode(self, batch):
        """Pass 2 (Verify) reuses Pass 1's KV headroom and decode_tracking."""
        bs = batch.batch_size()
        if bs == 0:
            return
        committed_lens = [int(req.kv.kv_committed_len) for req in batch.reqs]
        batch.seq_lens_cpu = torch.tensor(committed_lens, dtype=torch.int64)
        batch.seq_lens_sum = int(sum(committed_lens))
        if self.decode_tracking is not None:
            batch.decode_tracking = self.decode_tracking

    def filter_batch(
        self, new_indices: torch.Tensor, new_indices_cpu: list[int] | None = None
    ) -> None:
        keep = new_indices_cpu if new_indices_cpu is not None else new_indices.tolist()
        self.rids = [self.rids[i] for i in keep]
        idx = new_indices.to(device=self.candidates.device)
        self.candidates = self.candidates[idx]
        if self.decode_tracking is not None and self.decode_tracking.positions is not None:
            from sglang.srt.mem_cache.decode_tracking import DecodeTracking

            self.decode_tracking = DecodeTracking(
                positions=tuple(self.decode_tracking.positions[i] for i in keep),
                boundaries=self.decode_tracking.boundaries,
            )

    def merge_batch(self, other) -> None:
        if not isinstance(other, CloverVerifyRelayInput):
            raise RuntimeError(
                f"Cannot merge {type(other).__name__} into CloverVerifyRelayInput; "
                "a Clover PP microbatch holding drafted candidates must complete "
                "Verify before merging new requests."
            )
        if not other.rids:
            return
        if not self.rids:
            self.rids = list(other.rids)
            self.candidates = other.candidates
            self.decode_tracking = other.decode_tracking
            return
        self.rids = self.rids + list(other.rids)
        self.candidates = torch.cat(
            [self.candidates, other.candidates.to(self.candidates.device)], dim=0
        )
        if self.decode_tracking is not None and other.decode_tracking is not None:
            from sglang.srt.mem_cache.decode_tracking import DecodeTracking

            self.decode_tracking = DecodeTracking(
                positions=self.decode_tracking.positions
                + other.decode_tracking.positions,
                boundaries=self.decode_tracking.boundaries,
            )
        else:
            self.decode_tracking = None

    def reindex(self, rids: list[str]) -> "CloverVerifyRelayInput":
        by_rid = {rid: i for i, rid in enumerate(self.rids)}
        keep = [by_rid[rid] for rid in rids]
        take = torch.tensor(keep, dtype=torch.long, device=self.candidates.device)
        tracking = self.decode_tracking
        if tracking is not None and tracking.positions is not None:
            from sglang.srt.mem_cache.decode_tracking import DecodeTracking

            tracking = DecodeTracking(
                positions=tuple(tracking.positions[i] for i in keep),
                boundaries=tracking.boundaries,
            )
        return CloverVerifyRelayInput(
            rids=list(rids),
            candidates=self.candidates[take],
            decode_tracking=tracking,
        )


class CloverPreviewInput(SpecInput):
    """Fixed-width noncausal draft forward whose KV lengths already include the block.

    Graph replay rebuilds indices from the current batch's KV plan, including
    padded request slots.
    """

    def __init__(
        self,
        num_tokens_per_req: int,
        hidden_states: torch.Tensor | None = None,
    ):
        super().__init__(SpecInputType.CLOVER_DRAFT)
        if num_tokens_per_req <= 0:
            raise ValueError("Clover preview width must be positive")
        self.num_tokens_per_req = num_tokens_per_req
        self.hidden_states = hidden_states
        self.num_tokens_for_logprob_per_req = num_tokens_per_req

    @property
    def draft_token_num(self):
        return self.num_tokens_per_req

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices,
        paged_kernel_lens,
        paged_kernel_lens_sum,
        runner_ids,
        plan,
        kv_indices_buf=None,
        kind=IdSpaceKind.FULL,
        window=None,
    ):
        bs = req_pool_indices.numel()
        device = req_pool_indices.device
        width = self.num_tokens_per_req
        qo_indptr = torch.arange(
            0, (bs + 1) * width, width, dtype=torch.int32, device=device
        )
        kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(paged_kernel_lens, dim=0)
        if kv_indices_buf is not None:
            kv_indices = kv_indices_buf
        else:
            kv_indices = torch.empty(
                paged_kernel_lens_sum + 256, dtype=torch.int32, device=device
            )
        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=paged_kernel_lens,
            indptr=kv_indptr,
            out=kv_indices,
            kv_start_idx=None if window is None else window.start,
            kind=kind,
        )
        return kv_indices, kv_indptr, qo_indptr, None


class CloverVerifyInput(DFlashVerifyInput):
    def __init__(
        self,
        draft_token,
        positions,
        draft_token_num,
        *,
        capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL,
        **kwargs,
    ):
        super().__init__(
            draft_token=draft_token,
            positions=positions,
            draft_token_num=draft_token_num,
            capture_hidden_mode=capture_hidden_mode,
            **kwargs,
        )

    def __post_init__(self):
        super().__post_init__()
        self.spec_input_type = SpecInputType.CLOVER_VERIFY

    def prepare_for_verify(self, batch, target_worker):
        forward_batch, can_run_graph = super().prepare_for_verify(batch, target_worker)
        # The inherited GPU path already loaded graph buffers or eager metadata.
        if not batch.forward_mode.is_idle():
            forward_batch.mark_forward_metadata_ready(replan_equivalent=True)
        return forward_batch, can_run_graph
