# SPDX-License-Identifier: Apache-2.0
"""Clover-only preview attention and CUDA graphs over shared target weights."""

from functools import partial

import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    PrefillMetadata,
    fast_prefill_plan,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.clover_backend import CloverGDNAttnBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.speculative.clover_info import CloverPreviewInput


class CloverPreviewFlashInferBackend(FlashInferAttnBackend):
    def __init__(self, runner, block_size):
        super().__init__(runner)
        # A private preview backend config, never published to ServerArgs.
        self.dllm_config = DllmConfig(
            "Clover",
            {},
            block_size,
            runner.model_config.hf_config.mask_token_id,
            runner.max_running_requests,
            requires_separate_context_encoding=True,
        )
        self.is_dllm_model = True
        # Paged mode lets one plan cover prefix and block with host metadata.
        self.use_paged = True

    def init_forward_metadata(self, forward_batch):
        if not forward_batch.forward_mode.is_dllm_extend():
            return super().init_forward_metadata(forward_batch)

        if not isinstance(forward_batch.spec_info, CloverPreviewInput):
            raise TypeError("Clover preview requires CloverPreviewInput metadata")
        self._prepare_dequant_workspace_metadata_for_extend(forward_batch, False)
        self.indices_updater_prefill.update(
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch.seq_lens_cpu,
            forward_batch.seq_lens_sum,
            prefix_lens=forward_batch.extend_prefix_lens,
            prefill_wrappers=self.prefill_wrappers_paged,
            use_ragged=False,
            encoder_lens=forward_batch.encoder_lens,
            spec_info=forward_batch.spec_info,
            fixed_split_size=self.prefill_split_tile_size,
            extend_prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
            custom_kv_indices=self.dq_page_table,
            plan=forward_batch.iteration_ids,
        )
        self.forward_metadata = PrefillMetadata(
            self.prefill_wrappers_paged,
            False,
            not any(forward_batch.extend_prefix_lens_cpu),
        )

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        if not forward_batch.forward_mode.is_dllm_extend():
            return super().init_forward_metadata_out_graph(forward_batch, in_capture)

        spec_info = forward_batch.spec_info
        if not isinstance(spec_info, CloverPreviewInput):
            raise TypeError("Clover preview requires CloverPreviewInput metadata")
        bs = forward_batch.batch_size
        if in_capture:
            self._prepare_cuda_graph_metadata(
                bs,
                forward_batch.positions.numel(),
                forward_batch.forward_mode,
                spec_info,
            )
        self.indices_updater_prefill.update(
            forward_batch.req_pool_indices[:bs],
            forward_batch.seq_lens[:bs],
            (
                forward_batch.seq_lens_cpu[:bs]
                if forward_batch.seq_lens_cpu is not None
                else None
            ),
            forward_batch.seq_lens_sum,
            prefix_lens=forward_batch.seq_lens - self.dllm_config.block_size,
            prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
            use_ragged=False,
            encoder_lens=(
                forward_batch.encoder_lens[:bs]
                if forward_batch.encoder_lens is not None
                else None
            ),
            spec_info=spec_info,
            plan=forward_batch.iteration_ids,
        )
        if (
            in_capture
            and forward_batch.spec_info.custom_mask is None
            and self.use_paged
            and self.prefill_backend == "fa2"
            and self.dispatch_reason is None
        ):
            # The first plan populates _cached_module, which the replay planner reads.
            for wrapper in self.prefill_cuda_graph_metadata[forward_batch.batch_size]:
                wrapper.begin_forward = partial(fast_prefill_plan, wrapper)

    def _prepare_cuda_graph_metadata(self, bs, num_tokens, forward_mode, spec_info):
        super()._prepare_cuda_graph_metadata(bs, num_tokens, forward_mode, spec_info)
        if forward_mode.is_dllm_extend():
            self.forward_metadata.use_ragged = False

    def get_cuda_graph_seq_len_fill_value(self):
        return self.dllm_config.block_size


class CloverPreviewTritonBackend(TritonAttnBackend):
    """Triton preview attention backend for SM80+ (zero-write dense block + paged prefix)."""

    runs_decode: bool = False

    def __init__(self, runner, block_size):
        super().__init__(runner)
        # A private preview backend config, never published to ServerArgs.
        self.dllm_config = DllmConfig(
            "Clover",
            {},
            block_size,
            runner.model_config.hf_config.mask_token_id,
            runner.max_running_requests,
            requires_separate_context_encoding=True,
        )
        self.is_dllm_model = True
        self.is_draft_runner = True
        self.dllm_block_size = block_size
        self.dllm_req_width = block_size
        self.dllm_block_causal_graph = True
        self.dllm_zero_write_graph = True
        self.dllm_horizontal_pp_graph = False

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf=None,
        cuda_graph_num_kv_splits_buf=None,
    ):
        # Preview packs only the per-request prefix read stream (<= max_kv_len
        # per request), not per-draft-token rows.
        if kv_indices_buf is None:
            kv_indices_buf = torch.zeros(
                (max_bs * self.max_kv_len,),
                dtype=torch.int64,
                device=self.device,
            )
        super().init_cuda_graph_state(
            max_bs,
            max_num_tokens,
            kv_indices_buf=kv_indices_buf,
            cuda_graph_num_kv_splits_buf=cuda_graph_num_kv_splits_buf,
        )

    def init_forward_metadata(self, forward_batch):
        if not forward_batch.forward_mode.is_dllm_extend():
            return super().init_forward_metadata(forward_batch)
        if not isinstance(forward_batch.spec_info, CloverPreviewInput):
            raise TypeError("Clover preview requires CloverPreviewInput metadata")
        super().init_forward_metadata(forward_batch)
        self.forward_metadata.dllm_block_causal = True
        self.forward_metadata.dllm_block_size = (
            forward_batch.spec_info.num_tokens_per_req or self.dllm_block_size
        )
        self.forward_metadata.dllm_skip_all_kv_write = True
        if (
            forward_batch.extend_prefix_lens_cpu is not None
            and len(forward_batch.extend_prefix_lens_cpu) > 0
        ):
            self.forward_metadata.dllm_max_prefix_len = int(
                max(forward_batch.extend_prefix_lens_cpu)
            )

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        if not forward_batch.forward_mode.is_dllm_extend():
            return super().init_forward_metadata_out_graph(forward_batch, in_capture)
        if not isinstance(forward_batch.spec_info, CloverPreviewInput):
            raise TypeError("Clover preview requires CloverPreviewInput metadata")
        return super().init_forward_metadata_out_graph(forward_batch, in_capture)

    def get_cuda_graph_seq_len_fill_value(self):
        return self.dllm_config.block_size


def _select_preview_full_backend(runner, block_size):
    attn_backend = getattr(runner, "attn_backend", None)
    full_backend = getattr(attn_backend, "full_attn_backend", attn_backend)
    if isinstance(full_backend, TritonAttnBackend):
        backend_name = "triton"
    elif isinstance(full_backend, FlashInferAttnBackend):
        backend_name = "flashinfer"
    else:
        backend_name = None
        for attr in ("prefill_attention_backend_str", "decode_attention_backend_str"):
            val = getattr(runner, attr, None)
            if isinstance(val, str):
                backend_name = val
                break
        if backend_name is None:
            server_args = getattr(runner, "server_args", None)
            if server_args is not None:
                val = getattr(server_args, "attention_backend", None)
                if isinstance(val, str):
                    backend_name = val
        if backend_name is None:
            try:
                from sglang.srt.runtime_context import attention_backends

                prefill_b, decode_b = attention_backends()
                if isinstance(prefill_b, str):
                    backend_name = prefill_b
                elif isinstance(decode_b, str):
                    backend_name = decode_b
            except Exception:
                pass

    if backend_name == "triton":
        return CloverPreviewTritonBackend(runner, block_size)
    if backend_name in (None, "flashinfer"):
        return CloverPreviewFlashInferBackend(runner, block_size)
    raise ValueError(
        f"Unsupported Clover preview attention backend: {backend_name!r}. "
        "Expected 'triton' or 'flashinfer'."
    )


class CloverPreviewBackend(HybridLinearAttnBackend):
    def __init__(self, runner, block_size):
        self.block_size = block_size
        super().__init__(
            _select_preview_full_backend(runner, block_size),
            CloverGDNAttnBackend(runner),
            runner.model_config.hf_config.full_attention_layer_ids,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return self.block_size


class CloverDraftCudaGraphRunner(DecodeCudaGraphRunner):
    """Use native graph buffers/buckets, with Clover preview capture dispatch."""

    def capture(self):
        # Set before the base constructor sizes buffers and dummy batches.
        self.capture_forward_mode = ForwardMode.DLLM_EXTEND
        self.is_dllm = True
        self._verify_checkpoint_ids = None
        return super().capture()

    def get_spec_info(self, num_tokens, ragged_verify_layout=None):
        return CloverPreviewInput(self.captured_req_width)
