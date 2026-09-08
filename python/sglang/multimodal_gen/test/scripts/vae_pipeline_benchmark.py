# SPDX-License-Identifier: Apache-2.0
"""Real-weight streaming VAE parity/throughput driver (no DiT or frontend).

Run from the SGLang root with workspace-local cache environment variables.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.managers.vae_pipeline.service import (
    VaePipelineService,
)
from sglang.multimodal_gen.test.vae_utils import load_wan_vae


def latent(args, session, chunk, device):
    generator = torch.Generator(device=device).manual_seed(
        1234 + session * 10000 + chunk
    )
    return torch.randn(
        (1, 16, 3, args.height // 8, args.width // 8),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )


def worker(rank, args, port):
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(args.stages),
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )

    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1,
        sp_size=1,
        cfg_degree=1,
        dp_size=1,
        pipeline_parallel_degree=args.stages,
        dist_timeout=args.timeout,
    )
    device = torch.device(f"cuda:{rank}")
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16
    vae = load_wan_vae(args.model_path, device, dtype)
    expected = {}
    if rank == 0:
        with torch.inference_mode():
            for session in range(args.sessions):
                vae.reset_causal_decode_state()
                for chunk in range(min(args.chunks, args.reference_chunks)):
                    z = latent(args, session, chunk, device)
                    scale = vae.config.scaling_factor.to(z.device, z.dtype)
                    shift = vae.config.shift_factor.to(z.device, z.dtype)
                    out = vae.causal_decode((z / scale + shift).to(dtype))
                    expected[(session, chunk)] = (out / 2 + 0.5).clamp(0, 1).cpu()
            vae.reset_causal_decode_state()
    if args.synchronous:
        if args.stages != 1:
            raise ValueError("Synchronous native reference uses one GPU")
        results = []
        with torch.inference_mode():
            for session in range(args.sessions):
                vae.reset_causal_decode_state()
                start = time.perf_counter()
                pixels = 0
                first_s = None
                memory = []
                for chunk in range(args.chunks):
                    z = latent(args, session, chunk, device)
                    scale = vae.config.scaling_factor.to(z.device, z.dtype)
                    shift = vae.config.shift_factor.to(z.device, z.dtype)
                    out = (
                        vae.causal_decode((z / scale + shift).to(dtype)) / 2 + 0.5
                    ).clamp(0, 1)
                    torch.cuda.synchronize(device)
                    if first_s is None:
                        first_s = time.perf_counter() - start
                    ref = expected.get((session, chunk))
                    if ref is not None:
                        assert torch.equal(out.cpu(), ref)
                    pixels += out.shape[2]
                    memory.append(torch.cuda.memory_allocated(device))
                elapsed = time.perf_counter() - start
                results.append(
                    {
                        "session": session,
                        "chunks": args.chunks,
                        "pixels": pixels,
                        "elapsed_s": elapsed,
                        "fps": pixels / elapsed,
                        "first_chunk_s": first_s,
                        "max_abs": 0.0,
                        "memory_samples": memory,
                    }
                )
                print(
                    json.dumps(
                        {k: v for k, v in results[-1].items() if k != "memory_samples"}
                    ),
                    flush=True,
                )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {"stages": 1, "partition": "native", "sessions": results, "ranks": []},
                indent=2,
            )
        )
        dist.destroy_process_group()
        return
    # Measure service initialization separately from steady-state generation.
    service_started = time.perf_counter()
    service = VaePipelineService(
        vae,
        rank=rank,
        size=args.stages,
        device=device,
        shape=(1, 16, 3, args.height // 8, args.width // 8),
        dtype=dtype,
        capacity=args.slots,
        timeout_s=args.timeout,
        partition=args.partition,
    )
    service_startup_s = time.perf_counter() - service_started
    del vae
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    dist.barrier(group=service.groups[0])
    results = []
    if rank == args.fail_rank:
        original = service.shard.run_frame
        count = [0]

        def fail_frame(*a, **kw):
            count[0] += 1
            if count[0] >= 3:
                raise RuntimeError("injected VAE stage failure")
            return original(*a, **kw)

        service.shard.run_frame = fail_frame
    dist.barrier(group=service.groups[0])
    try:
        if rank == 0:
            if args.cancel_test:
                gate = threading.Event()
                original_frame = service.shard.run_frame

                def held_frame(*a, **kw):
                    if not gate.wait(args.timeout):
                        raise TimeoutError("Cancel test gate")
                    return original_frame(*a, **kw)

                service.shard.run_frame = held_frame
                cancel_tickets = []
                for i in range(args.slots):
                    req = SimpleNamespace(
                        latents=latent(args, 99, i, device),
                        realtime_session_id="cancel",
                        request_id=f"cancel-{i}",
                        block_idx=i,
                    )
                    cancel_tickets.append(service.try_submit(req))
                drained = service.cancel("cancel")
                gate.set()
                errors = []
                while not drained.is_set():
                    kind, value = service.events.get(timeout=args.timeout)
                    if kind == "completed":
                        assert value.error == "VAE session cancelled"
                        errors.append(value.ticket)
                        service.ack(value.ticket)
                    elif kind == "drained":
                        service.finish_drain(value)
                    elif kind == "failed":
                        raise RuntimeError(value)
                assert errors == cancel_tickets
                service.shard.run_frame = original_frame
                print("Cancellation drained every accepted ticket", flush=True)
            for session in range(args.sessions):
                submitted = completed = pixels = 0
                start = time.perf_counter()
                first_s = None
                max_abs = 0.0
                memory_samples = []
                while completed < args.chunks:
                    while submitted < args.chunks:
                        z = latent(args, session, submitted, device)
                        ready = torch.cuda.Event()
                        ready.record()
                        req = SimpleNamespace(
                            latents=z,
                            realtime_session_id=f"session-{session}",
                            request_id=f"s{session}-c{submitted}",
                            block_idx=submitted,
                            quality="lossless",
                        )
                        ticket = service.try_submit(req, ready)
                        if ticket is None:
                            break
                        submitted += 1
                    kind, value = service.events.get(timeout=args.timeout)
                    if kind == "failed":
                        raise RuntimeError(value)
                    if kind != "completed":
                        continue
                    if value.error:
                        raise RuntimeError(value.error)
                    if first_s is None:
                        first_s = time.perf_counter() - start
                    expected_frames = 9 if value.ticket.chunk_idx == 0 else 12
                    assert value.output.shape == (
                        1,
                        3,
                        expected_frames,
                        args.height,
                        args.width,
                    )
                    reference = expected.get((session, value.ticket.chunk_idx))
                    if reference is not None:
                        actual = value.output.cpu()
                        difference = (reference - actual).abs().max().item()
                        max_abs = max(max_abs, difference)
                        if not torch.equal(reference, actual):
                            raise AssertionError(
                                f"VAE parity failed: P={args.stages} chunk={value.ticket.chunk_idx} max_abs={difference}"
                            )
                    pixels += expected_frames
                    service.ack(value.ticket)
                    completed += 1
                    memory_samples.append(torch.cuda.memory_allocated(device))
                    if args.consumer_delay:
                        time.sleep(args.consumer_delay)
                elapsed = time.perf_counter() - start
                done = service.drain(f"session-{session}")
                while not done.is_set():
                    kind, value = service.events.get(timeout=args.timeout)
                    if kind == "drained":
                        service.finish_drain(value)
                    elif kind == "failed":
                        raise RuntimeError(value)
                result = {
                    "session": session,
                    "chunks": args.chunks,
                    "pixels": pixels,
                    "elapsed_s": elapsed,
                    "fps": pixels / elapsed,
                    "first_chunk_s": first_s,
                    "max_abs": max_abs,
                    "memory_samples": memory_samples,
                }
                results.append(result)
                print(
                    json.dumps(
                        {k: v for k, v in result.items() if k != "memory_samples"}
                    ),
                    flush=True,
                )
        else:
            if not service.finished.wait(args.timeout * 4):
                raise RuntimeError("VAE worker timed out")
            if service.failed:
                raise RuntimeError(service.failed)
    finally:
        service.close()
    if service.failed:
        raise RuntimeError(service.failed)
    rows = [None] * args.stages
    rank_metrics = service.metrics()
    rank_metrics["startup_s"] = service_startup_s
    dist.all_gather_object(rows, rank_metrics, group=service.groups[0])
    if rank == 0:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "stages": args.stages,
                    "partition": args.partition,
                    "plan": asdict(service.plan),
                    "profile": service.profile,
                    "sessions": results,
                    "ranks": rows,
                },
                indent=2,
            )
        )
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path", default="../ckpts/SelfForcingWan-T2V-1.3B-Diffusers"
    )
    parser.add_argument("--synchronous", action="store_true")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--cancel-test", action="store_true")
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--reference-chunks", type=int, default=3)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--slots", type=int, default=4, help="Simulated decoder admission capacity"
    )
    parser.add_argument("--partition", choices=("profile", "equal"), default="profile")
    parser.add_argument("--consumer-delay", type=float, default=0)
    parser.add_argument("--fail-rank", type=int, default=-1)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(args, port), nprocs=args.stages, join=True)


if __name__ == "__main__":
    main()
