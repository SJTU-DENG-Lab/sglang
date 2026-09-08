# SPDX-License-Identifier: Apache-2.0
"""Startup-only GPU module and physical-edge profiling."""

from __future__ import annotations

import hashlib
import statistics
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.managers.vae_pipeline.plan import (
    PartitionPlan,
    balanced_partition,
    digest,
    load_profile,
    save_profile,
)

_RUNTIME_ROOT = Path(__file__).resolve().parents[2]
_PROFILE_RUNTIME_SOURCES = (
    "managers/vae_pipeline/service.py",
    "managers/vae_pipeline/request_state.py",
    "managers/vae_pipeline/plan.py",
    "managers/vae_pipeline/profiler.py",
    "distributed/pipeline_transport.py",
)


def profile_source_files(adapter) -> tuple[Path, ...]:
    """Collect explicit runtime and model dependencies across package boundaries."""
    paths = {_RUNTIME_ROOT / name for name in _PROFILE_RUNTIME_SOURCES}
    paths.update(Path(name) for name in adapter.source_files)
    return tuple(sorted({path.resolve() for path in paths}))


def source_fingerprint(adapter) -> str:
    source = hashlib.sha256()
    for path in profile_source_files(adapter):
        try:
            name = path.relative_to(_RUNTIME_ROOT).as_posix()
        except ValueError:
            name = path.as_posix()
        source.update(name.encode())
        source.update(b"\0")
        source.update(path.read_bytes())
        source.update(b"\0")
    return source.hexdigest()


def percentile(xs, p):
    values = sorted(xs)
    return values[min(len(values) - 1, int((len(values) - 1) * p + 0.5))]


@torch.inference_mode()
def measure_units(
    adapter, shape, device, dtype, warm=4, timed=8, input_dtype=torch.bfloat16
):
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


def profile_key(adapter, shape, dtype, rank, size, cpu_group, model_path, device):
    props = torch.cuda.get_device_properties(device)
    info = {
        "name": props.name,
        "capability": [props.major, props.minor],
        "uuid": str(getattr(props, "uuid", device)),
    }
    gpus = [None] * size
    dist.all_gather_object(gpus, info, group=cpu_group)
    if len({g["name"] for g in gpus}) != 1:
        raise ValueError("VAE v1 compute profiling requires homogeneous GPUs")
    path = Path(model_path)
    if (path / "vae").is_dir():
        path /= "vae"
    weights = [
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(path.glob("*"))
        if p.suffix in (".json", ".safetensors")
    ]
    topology = ""
    if rank == 0:
        try:
            topology = subprocess.check_output(
                ["nvidia-smi", "topo", "-m"], text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            topology = "unavailable"
    topo = [topology]
    dist.broadcast_object_list(topo, src=0, group=cpu_group)
    return {
        "adapter": adapter.version,
        "source": source_fingerprint(adapter),
        "shape": list(shape),
        "dtype": str(dtype),
        "layout": "contiguous",
        "quality": "lossless",
        "compile": False,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpus": gpus,
        "topology": topo[0],
        "model_path": str(path.resolve()),
        "weights": [list(w) for w in weights],
    }


def prepare_plan(
    adapter,
    shape,
    dtype,
    rank,
    size,
    groups,
    model_path,
    cache_dir,
    device,
    input_dtype=torch.bfloat16,
):
    cpu, edges, result_group = groups
    key = profile_key(adapter, shape, dtype, rank, size, cpu, model_path, device)
    key["input_dtype"] = str(input_dtype)
    path = Path(cache_dir) / (digest(key) + ".json")
    packet = [load_profile(path, key) if rank == 0 else None]
    dist.broadcast_object_list(packet, src=0, group=cpu)
    profile = packet[0]
    if profile is None:
        packet = [
            measure_units(adapter, shape, device, dtype, input_dtype=input_dtype)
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
        if rank == 0:
            save_profile(path, key, profile)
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
