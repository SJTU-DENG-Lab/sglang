# SPDX-License-Identifier: Apache-2.0
"""Exercise real SGLang decoder workers and Mooncake TCP latent transfer."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
import zmq
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import unpack_tensors
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    TransferAllocMsg,
    TransferReadyMsg,
    decode_transfer_msg,
    encode_transfer_msg,
    is_transfer_message,
)
from sglang.multimodal_gen.runtime.models.vaes.pipeline.wan import load_wan_vae
from sglang.multimodal_gen.runtime.utils.realtime_video import (
    RAW_FRAME_BATCH_SIZES_FIELD,
    RAW_FRAME_TENSOR_FIELD,
    unpack_raw_frame_batches,
)


class ReadyWriter:
    def send(self, value):
        print("decoder-ready", value, flush=True)


def role_worker(rank, args, ports):
    from sglang.multimodal_gen.runtime.managers.gpu_worker import run_scheduler_process
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    sa = ServerArgs.from_kwargs(
        model_path=args.model_path,
        pipeline_class_name="WanCausalDMDRealtimePipeline",
        backend="sglang",
        disagg_role="decoder",
        disagg_mode=True,
        enable_async_vae=True,
        vae_pipeline_parallel_size=args.stages,
        num_gpus=args.stages,
        warmup_resolutions=["64x64"],
        warmup_mode="off",
        performance_mode="manual",
        pool_work_endpoint=f"tcp://127.0.0.1:{ports[0]}",
        pool_result_endpoint=f"tcp://127.0.0.1:{ports[1]}",
        scheduler_port=ports[2],
        master_port=ports[3],
        disagg_server_addr=f"127.0.0.1:{ports[1] - 3}",
        log_level="warning",
        dist_timeout=60,
        vae_cpu_offload=False,
        use_fsdp_inference=False,
    )
    sa.pipeline_config.vae_precision = "bf16"
    sa.pipeline_config.vae_decode_precision = "bf16"
    run_scheduler_process(
        local_rank=rank,
        rank=rank,
        master_port=ports[3],
        server_args=sa,
        pipe_writer=ReadyWriter(),
        task_pipe_r=None,
        result_pipe_w=None,
        task_pipes_to_slaves=[],
        result_pipes_from_slaves=[],
    )


def ports_free(count):
    sockets = []
    for _ in range(count):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
    ports = [sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    return ports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument(
        "--launch-role",
        action="store_true",
        help="Exercise the actual standalone role CLI",
    )
    parser.add_argument("--raw-frames", action="store_true")
    parser.add_argument("--preallocated", action="store_true")
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument(
        "--model-path", default="../ckpts/SelfForcingWan-T2V-1.3B-Diffusers"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.environ["MOONCAKE_PROTOCOL"] = "tcp"
    os.environ["MC_FORCE_TCP"] = "1"
    ports = ports_free(4)
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.bind(f"tcp://127.0.0.1:{ports[1]}")
    push = context.socket(zmq.PUSH)
    push.connect(f"tcp://127.0.0.1:{ports[0]}")
    if args.launch_role:
        command = [
            sys.executable,
            "-m",
            "sglang.multimodal_gen.runtime.launch_server",
            "--model-path",
            args.model_path,
            "--pipeline-class-name",
            "WanCausalDMDRealtimePipeline",
            "--backend",
            "sglang",
            "--disagg-role",
            "decoder",
            "--disagg-server-addr",
            f"127.0.0.1:{ports[1] - 3}",
            "--scheduler-port",
            str(ports[0]),
            "--master-port",
            str(ports[3]),
            "--num-gpus",
            str(args.stages),
            "--enable-async-vae",
            "--vae-pipeline-parallel-size",
            str(args.stages),
            "--warmup-resolutions",
            "64x64",
            "--vae-decode-precision",
            "bf16",
            "--performance-mode",
            "manual",
            "--log-level",
            "warning",
        ]
        children = subprocess.Popen(command, start_new_session=True)
    else:
        children = mp.spawn(
            role_worker, args=(args, ports), nprocs=args.stages, join=False
        )

    def join_children(timeout):
        if not args.launch_role:
            return children.join(timeout=timeout)
        try:
            code = children.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        if code:
            raise RuntimeError(f"Decoder role CLI exited with code {code}")
        return True

    manager = None
    try:
        if not pull.poll(240000):
            join_children(0)
            raise TimeoutError("Decoder registration timed out")
        registration = decode_transfer_msg(pull.recv_multipart())
        assert registration["msg_type"] == "transfer_register", registration
        torch.cuda.set_device(args.stages)  # producer/reference uses a separate GPU
        from sglang.multimodal_gen.runtime.disaggregation.transport.buffer import (
            TransferTensorBuffer,
        )
        from sglang.multimodal_gen.runtime.disaggregation.transport.engine import (
            create_transfer_engine,
        )
        from sglang.multimodal_gen.runtime.disaggregation.transport.manager import (
            DiffusionTransferManager,
        )

        manager = DiffusionTransferManager(
            engine=create_transfer_engine("127.0.0.1", gpu_id=args.stages),
            buffer=TransferTensorBuffer(pool_size=16 * 1024 * 1024, device="cpu"),
        )
        vae = load_wan_vae(args.model_path, f"cuda:{args.stages}", torch.bfloat16)
        results = []
        free_slots = (
            list(registration.get("preallocated_slots", []))
            if args.preallocated
            else []
        )
        for session in range(2):
            vae.reset_causal_decode_state()
            submitted = completed = 0
            pending = {}
            ready_messages = {}
            next_ready = 0

            def publish_ready(message, ready_messages=ready_messages):
                nonlocal next_ready
                ready_messages[message.scalar_fields["block_idx"]] = message
                while next_ready in ready_messages:
                    push.send_multipart(
                        encode_transfer_msg(ready_messages.pop(next_ready))
                    )
                    next_ready += 1

            start = time.perf_counter()
            while completed < args.chunks:
                while submitted < args.chunks and len(pending) < 4:
                    rid = f"integration-s{session}-c{submitted}"
                    gen = torch.Generator(device=f"cuda:{args.stages}").manual_seed(
                        session * 100 + submitted
                    )
                    z = torch.randn(
                        (1, 16, 3, 8, 8),
                        device=f"cuda:{args.stages}",
                        dtype=torch.bfloat16,
                        generator=gen,
                    )
                    with torch.inference_mode():
                        scale = vae.config.scaling_factor.to(z.device, z.dtype)
                        shift = vae.config.shift_factor.to(z.device, z.dtype)
                        reference = (
                            ((vae.causal_decode(z / scale + shift) / 2) + 0.5)
                            .clamp(0, 1)
                            .cpu()
                        )
                    fields = {
                        "request_id": rid,
                        "realtime_session_id": f"integration-{session}",
                        "block_idx": submitted,
                        "height": 64,
                        "width": 64,
                        "num_frames": 9,
                        "prompt": "VAE integration",
                        "save_output": False,
                        "return_file_paths_only": False,
                        "return_raw_frames": args.raw_frames,
                    }
                    staged, event = manager.stage_tensors_async(
                        rid, {"latents": z.cpu()}, fields
                    )
                    if event:
                        event.synchronize()
                    assert staged is not None
                    prealloc = free_slots.pop() if free_slots else None
                    pending[rid] = (staged, reference, prealloc)
                    if prealloc is not None:
                        assert manager.push_to_peer(
                            rid,
                            registration["session_id"],
                            prealloc["addr"],
                            staged.slot.size,
                        )
                        manager.free_staged(rid)
                        publish_ready(
                            TransferReadyMsg(
                                request_id=rid,
                                manifest=staged.manifest,
                                slot_offset=prealloc["offset"],
                                scalar_fields={
                                    **staged.scalar_fields,
                                    "_prealloc_slot_id": prealloc["slot_id"],
                                },
                            )
                        )
                    else:
                        push.send_multipart(
                            encode_transfer_msg(
                                TransferAllocMsg(
                                    request_id=rid, data_size=staged.slot.size
                                )
                            )
                        )
                    submitted += 1
                if not pull.poll(60000):
                    join_children(0)
                    raise TimeoutError("Decoder response timed out")
                frames = pull.recv_multipart()
                if is_transfer_message(frames):
                    msg = decode_transfer_msg(frames)
                    assert msg["msg_type"] == "transfer_allocated", msg
                    rid = msg["request_id"]
                    staged, _, _ = pending[rid]
                    assert manager.push_to_peer(
                        rid,
                        msg["session_id"],
                        msg["pool_ptr"] + msg["slot_offset"],
                        staged.slot.size,
                    )
                    manager.free_staged(rid)
                    publish_ready(
                        TransferReadyMsg(
                            request_id=rid,
                            manifest=staged.manifest,
                            slot_offset=msg["slot_offset"],
                            scalar_fields=staged.scalar_fields,
                        )
                    )
                else:
                    tensors, fields = unpack_tensors(frames, device="cpu")
                    assert not fields.get("error"), fields
                    _, reference, prealloc = pending.pop(fields["request_id"])
                    if prealloc is not None:
                        free_slots.append(prealloc)
                    if args.raw_frames:
                        batches = unpack_raw_frame_batches(
                            tensors[RAW_FRAME_TENSOR_FIELD],
                            fields[RAW_FRAME_BATCH_SIZES_FIELD],
                        )
                        pixels = (
                            (reference[0] * 255)
                            .clamp(0, 255)
                            .to(torch.uint8)
                            .permute(1, 2, 3, 0)
                            .contiguous()
                            .numpy()
                        )
                        assert batches == [[frame.tobytes() for frame in pixels]]
                    else:
                        actual = tensors["output"]
                        assert torch.equal(reference, actual), (
                            (reference - actual).abs().max()
                        )
                    completed += 1
            results.append(
                {
                    "session": session,
                    "chunks": completed,
                    "elapsed_s": time.perf_counter() - start,
                    "bit_exact": True,
                }
            )
            push.send_multipart(
                encode_transfer_msg(
                    {
                        "msg_type": "transfer_release_realtime_session",
                        "realtime_session_id": f"integration-{session}",
                    }
                )
            )
        push.send_multipart(encode_transfer_msg({"msg_type": "transfer_shutdown"}))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if join_children(1):
                break
        else:
            raise TimeoutError("Decoder shutdown timed out")
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(json.dumps(results), flush=True)
    finally:
        if args.launch_role:
            if children.poll() is None:
                os.killpg(children.pid, signal.SIGTERM)
                try:
                    children.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(children.pid, signal.SIGKILL)
                    children.wait(timeout=5)
        else:
            for process in children.processes:
                if process.is_alive():
                    process.terminate()
            for process in children.processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
        if manager is not None:
            manager.cleanup()
        push.close(linger=0)
        pull.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()
