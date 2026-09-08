# SPDX-License-Identifier: Apache-2.0
"""Persistent service integration, confined to the opt-in decoder role."""

from __future__ import annotations

import queue
import time
from collections import deque
from pathlib import Path

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    TransferMsgType,
    decode_transfer_msg,
)
from sglang.multimodal_gen.runtime.managers.vae_pipeline.service import (
    VaePipelineService,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.vae import (
    CausalVaeDecodingStage,
)
from sglang.multimodal_gen.runtime.utils.precision import resolve_decode_precision
from sglang.multimodal_gen.runtime.warmup_request_builder import (
    get_model_sampling_defaults,
)


def initialize_service(scheduler):
    worker, args = scheduler.worker, scheduler.server_args
    stages = [
        s for s in worker.pipeline.stages if isinstance(s, CausalVaeDecodingStage)
    ]
    if len(stages) != 1 or len(worker.pipeline.stages) != 1:
        raise ValueError(
            "Async VAE requires a decoder pipeline containing one CausalVaeDecodingStage"
        )
    defaults = get_model_sampling_defaults(args)
    width, height = defaults.width or 832, defaults.height or 480
    if args.warmup_resolutions:
        parts = str(args.warmup_resolutions[0]).lower().split("x")
        if len(parts) != 2:
            raise ValueError("Async VAE warmup resolution must be WIDTHxHEIGHT")
        width, height = map(int, parts)
    chunk = int(
        getattr(args.pipeline_config.dit_config.arch_config, "num_frames_per_block", 3)
    )
    if width % 8 or height % 8 or min(width, height, chunk) <= 0:
        raise ValueError("Invalid Wan VAE profile shape")
    dtype = resolve_decode_precision(args, "vae")
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Async VAE v1 supports fp32 and bf16")
    stage = stages[0]
    stage.load_model()
    vae = stage.vae.to(device=f"cuda:{worker.local_rank}", dtype=dtype)
    # Identical layout across P=1 and P>1, independent of loader auto-tuning.
    for module in vae.modules():
        if isinstance(module, torch.nn.Conv3d):
            module.weight.data = module.weight.data.contiguous()
    scheduler._compute_ready_queue = queue.Queue()
    service = VaePipelineService(
        vae,
        rank=scheduler.gpu_id,
        size=args.vae_pipeline_parallel_size,
        device=f"cuda:{worker.local_rank}",
        shape=(1, 16, chunk, height // 8, width // 8),
        dtype=dtype,
        input_dtype={
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[args.pipeline_config.dit_precision],
        model_path=args.model_paths.get("vae", args.model_path),
        cache_dir=Path(envs.SGLANG_DIFFUSION_CACHE_ROOT) / "vae_pipeline",
        capacity=args.disagg_max_slots_per_instance,
        timeout_s=args.dist_timeout or 180,
        event_sink=lambda kind, data: scheduler._compute_ready_queue.put(
            ("vae_" + kind, data)
        ),
    )
    # Replace both owners, so the discarded full decoder cannot pin unused weights.
    stage.vae = service.shard
    worker.pipeline.add_module("vae", service.shard)
    worker.vae_pipeline = service
    scheduler._vae_service = service


def release_input(scheduler, request_id, prealloc_slot_id, load_event=None):
    if load_event is not None:
        load_event.synchronize()
    if prealloc_slot_id is not None:
        with scheduler._transfer_manager._lock:
            scheduler._transfer_manager._pending_receives.pop(request_id, None)
    else:
        scheduler._transfer_manager.free_receive_slot(request_id)


def event_loop(scheduler):
    service = scheduler._vae_service
    if scheduler.gpu_id != 0:
        while not service.finished.wait(0.1):
            pass
        if service.failed:
            raise RuntimeError(service.failed)
        return

    pending = {}
    deferred = deque()
    shutdown = False

    def submit(data):
        req, load_event, request_id, slot = data
        try:
            if shutdown:
                raise ValueError("VAE decoder is shutting down")
            if service.admission.closing:
                return False
            upstream_error = getattr(req, "_disagg_error", None)
            if upstream_error:
                raise ValueError(f"Upstream error: {upstream_error}")
            ticket = service.try_submit(req, load_event)
            if ticket is None:
                return False
            pending[request_id] = (req, slot, ticket, time.monotonic())
        except (TypeError, ValueError, RuntimeError) as exc:
            release_input(scheduler, request_id, slot, load_event)
            scheduler._send_decoder_output(OutputBatch(error=str(exc)), request_id)
        return True

    try:
        while scheduler._running:
            try:
                kind, data = scheduler._compute_ready_queue.get(timeout=0.1)
            except queue.Empty:
                if service.failed:
                    raise RuntimeError(service.failed)
                continue
            if kind == "transfer_compute":
                if deferred or not submit(data):
                    deferred.append(data)
            elif kind == "transfer_control":
                msg = decode_transfer_msg(data)
                if msg["msg_type"] == TransferMsgType.RELEASE_REALTIME_SESSION:
                    service.cancel(msg.get("realtime_session_id", ""))
                elif msg["msg_type"] == "transfer_shutdown":
                    shutdown = True
                else:
                    scheduler._handle_transfer_msg(data)
            elif kind == "vae_input_consumed":
                item = pending.get(data.request_id)
                if item:
                    release_input(scheduler, data.request_id, item[1])
            elif kind == "vae_completed":
                item = pending.pop(data.ticket.request_id, None)
                if item is not None:
                    req, _slot, ticket, started = item
                    output = OutputBatch(
                        output=data.output, error=data.error, metrics=req.metrics
                    )
                    try:
                        if not output.error:
                            output.output = (
                                scheduler.server_args.pipeline_config.post_decoding(
                                    output.output, scheduler.server_args
                                )
                            )
                            scheduler.worker._materialize_output_transport(
                                output, req, lambda _: None
                            )
                        if output.metrics is not None:
                            output.metrics.total_duration_ms = (
                                time.monotonic() - started
                            ) * 1000
                        scheduler._send_decoder_output(output, ticket.request_id)
                    except Exception as exc:  # noqa: BLE001 -- deliver a terminal error to the request owner
                        scheduler._send_decoder_output(
                            OutputBatch(error=f"VAE output finalization failed: {exc}"),
                            ticket.request_id,
                        )
                    finally:
                        service.ack(ticket)
            elif kind == "vae_drained":
                service.finish_drain(data)
            elif kind == "vae_failed":
                # Completion errors were queued before this fatal event.
                raise RuntimeError(data)

            while deferred and submit(deferred[0]):
                deferred.popleft()
            if shutdown and not pending and not deferred:
                break
    finally:
        scheduler._running = False
        service.close()
        scheduler._cleanup_disagg()
