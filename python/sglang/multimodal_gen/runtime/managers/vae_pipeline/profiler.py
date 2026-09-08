# SPDX-License-Identifier: Apache-2.0
"""Startup-only GPU module and physical-edge profiling."""

from __future__ import annotations

import statistics
from dataclasses import asdict

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.managers.vae_pipeline.plan import (
    PartitionPlan,
    balanced_partition,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


def _validate_homogeneous_devices(device, size, cpu_group):
    """Rank-zero compute measurements require the same GPU model on every rank."""
    if size == 1:
        return
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    name = current_platform.get_device_name(index)
    names = [None] * size
    dist.all_gather_object(names, name, group=cpu_group)
    if len(set(names)) != 1:
        raise ValueError("VAE v1 compute profiling requires homogeneous GPUs")


def percentile(xs, p):
    values = sorted(xs)
    return values[min(len(values) - 1, int((len(values) - 1) * p + 0.5))]


@torch.inference_mode()
def measure_units(adapter, shape, device, warm=4, timed=8, input_dtype=torch.bfloat16):
    shard = adapter.shard(0, len(adapter.units), first=True, last=True)
    generator = torch.Generator(device=device).manual_seed(7321)
    z = torch.randn(shape, device=device, dtype=input_dtype, generator=generator)
    n = len(adapter.units)
    samples = [[] for _ in range(n + 2)]
    shapes = {}
    first_times = None
    sequence = 0
    for chunk in range(warm + timed):
        pre0, pre1 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        pre0.record()
        x = shard.prelude(z)
        pre1.record()
        frames = []
        for f in range(shape[2]):
            first = sequence == 0
            h = x[:, :, f : f + 1]
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(n + 2)]
            frame_shapes = [list(h.shape)]

            def after_unit(i, value, ev=ev, frame_shapes=frame_shapes):
                ev[i + 1].record()
                frame_shapes.append(list(value.shape))

            ev[0].record()
            h = shard.run_frame(h, first=first, after_unit=after_unit)
            h = shard.epilogue(h)
            ev[n + 1].record()
            shapes["first" if first else "steady"] = frame_shapes
            frames.append((ev, first))
            sequence += 1
        # Startup measurements synchronize; the runtime never does a global sync.
        torch.cuda.synchronize(device)
        if chunk >= warm:
            samples[0].append(pre0.elapsed_time(pre1) / shape[2])
        for ev, first in frames:
            durations = [ev[i].elapsed_time(ev[i + 1]) for i in range(n + 1)]
            if first:
                first_times = durations
            if chunk >= warm:
                for i, value in enumerate(durations):
                    samples[i + 1].append(value)
    shard.reset()
    return {
        "names": [u.name for u in adapter.units],
        "unit_ms": [statistics.median(v) for v in samples[1:-1]],
        "unit_p95_ms": [percentile(v, 0.95) for v in samples[1:-1]],
        "prelude_ms": statistics.median(samples[0]),
        "epilogue_ms": statistics.median(samples[-1]),
        "first_unit_ms": first_times,
        "shapes": shapes,
    }


@torch.inference_mode()
def measure_transfer(src, dst, group, shape, dtype, rank, device, warm=5, timed=20):
    if rank not in (src, dst):
        return None
    tensor = torch.empty(shape, device=device, dtype=dtype)
    samples = []
    for i in range(warm + timed):
        if rank == src:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            # Match the runtime's explicit reusable contiguous send buffer.
            packed = tensor.contiguous().clone()
            dist.send(packed, dst=dst, group=group)
            end.record()
            end.synchronize()
            if i >= warm:
                samples.append(start.elapsed_time(end))
        else:
            dist.recv(tensor, src=src, group=group)
    return statistics.median(samples) if rank == src else None


def prepare_plan(
    adapter,
    shape,
    dtype,
    rank,
    size,
    groups,
    device,
    input_dtype=torch.bfloat16,
):
    """Measure this deployment once at startup and agree on a contiguous plan."""
    cpu, edges, result_group = groups
    _validate_homogeneous_devices(device, size, cpu)
    packet = [
        measure_units(adapter, shape, device, input_dtype=input_dtype)
        if rank == 0
        else None
    ]
    dist.broadcast_object_list(packet, src=0, group=cpu)
    profile = packet[0]
    n = len(profile["names"])
    boundary_ms = []
    for s, group in enumerate(edges):
        row = [0.0] * (n + 1)
        for cut in range(1, n):
            cost = measure_transfer(
                s,
                s + 1,
                group,
                profile["shapes"]["steady"][cut],
                dtype,
                rank,
                device,
            )
            packet = [cost if rank == s else None]
            dist.broadcast_object_list(packet, src=s, group=cpu)
            row[cut] = packet[0]
        boundary_ms.append(row)
    return_ms = 0.0
    if size > 1:
        cost = measure_transfer(
            size - 1,
            0,
            result_group,
            profile["shapes"]["steady"][-1],
            torch.float32,
            rank,
            device,
        )
        packet = [cost if rank == size - 1 else None]
        dist.broadcast_object_list(packet, src=size - 1, group=cpu)
        return_ms = packet[0]
    profile["boundary_ms"] = boundary_ms
    profile["return_ms"] = return_ms
    plan = balanced_partition(
        profile["unit_ms"],
        size,
        profile["boundary_ms"],
        profile["prelude_ms"],
        profile["epilogue_ms"] + profile["return_ms"],
    )
    packet = [asdict(plan) if rank == 0 else None]
    dist.broadcast_object_list(packet, src=0, group=cpu)
    agreed = PartitionPlan(tuple(packet[0]["cuts"]), tuple(packet[0]["stage_ms"]))
    if agreed.digest != plan.digest:
        raise RuntimeError("VAE ranks disagree on the partition digest")
    agreed.validate(len(adapter.units), size)
    return agreed, profile
