# SPDX-License-Identifier: Apache-2.0
"""Bounded NCCL payload channels with interruptible ZMQ control headers.

Sockets have one owning thread. Two receive slots are credits: a slot cannot
receive again until its consumer's CUDA event completes. Send slots likewise
retain their tensor until NCCL finishes. No device-wide synchronization.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta

import torch
import torch.distributed as dist
import zmq


def create_pipeline_groups(size, timeout_s=180):
    timeout = timedelta(seconds=timeout_s)
    cpu = dist.new_group(list(range(size)), backend="gloo", timeout=timeout)
    edges = [
        dist.new_group([i, i + 1], backend="nccl", timeout=timeout)
        for i in range(size - 1)
    ]
    result = (
        dist.new_group([0, size - 1], backend="nccl", timeout=timeout)
        if size > 1
        else None
    )
    return cpu, edges, result


@dataclass
class Received:
    header: dict
    tensor: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None
    release: object = None
    enqueued_at: float = field(default_factory=time.perf_counter)


class _Slot:
    def __init__(self):
        self.host_ready = threading.Event()
        self.host_ready.set()
        self.done = None
        self.tensor = None

    def acquire(self, stopped):
        while not self.host_ready.wait(0.1):
            if stopped.is_set():
                raise RuntimeError("VAE channel stopped")
        if self.done is not None:
            while not self.done.query():
                if stopped.wait(0.001):
                    raise RuntimeError("VAE channel stopped")
        self.host_ready.clear()

    def release(self, event):
        self.done = event
        self.host_ready.set()


def bind_endpoint(context):
    sock = context.socket(zmq.PULL)
    sock.setsockopt(zmq.LINGER, 0)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    return sock, f"tcp://127.0.0.1:{port}"


class TensorChannel:
    def __init__(
        self,
        *,
        context,
        endpoint,
        socket,
        src,
        dst,
        group,
        rank,
        device,
        stopped,
        fail,
        allowed_shapes,
        dtype,
    ):
        self.context, self.endpoint, self.socket = context, endpoint, socket
        self.src, self.dst, self.group = src, dst, group
        self.rank, self.device = rank, device
        self.stopped, self.fail = stopped, fail
        self.allowed_shapes = {tuple(s) for s in allowed_shapes}
        self.dtype = dtype
        self.slots = [_Slot(), _Slot()]
        self.counter = 0
        self.items = queue.Queue(maxsize=2)
        self.thread = None
        self.stream = torch.cuda.Stream(device=device)
        self.push = None
        self.timings = deque(maxlen=2048)

    def _put(self, item):
        while not self.stopped.is_set():
            try:
                self.items.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def start_receiver(self):
        if self.rank != self.dst:
            return
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        torch.cuda.set_device(self.device)
        try:
            while not self.stopped.is_set():
                if not self.socket.poll(100):
                    continue
                header = self.socket.recv_json()
                if header["kind"] != "frame":
                    self._put(Received(header))
                    if header["kind"] == "stop":
                        break
                    continue
                shape = tuple(header["shape"])
                if shape not in self.allowed_shapes:
                    raise ValueError(f"Unexpected VAE activation shape {shape}")
                slot = self.slots[self.counter % 2]
                slot.acquire(self.stopped)
                if slot.tensor is None or tuple(slot.tensor.shape) != shape:
                    slot.tensor = torch.empty(
                        shape, device=self.device, dtype=self.dtype
                    )
                with torch.cuda.stream(self.stream):
                    dist.irecv(slot.tensor, src=self.src, group=self.group).wait()
                    ready = torch.cuda.Event()
                    ready.record()
                self._put(Received(header, slot.tensor, ready, slot.release))
                self.counter += 1
        except Exception as exc:  # noqa: BLE001 -- deliver a terminal error to the request owner
            if not self.stopped.is_set():
                self.fail(exc)
        finally:
            self.socket.close()

    def send(self, header, tensor=None, ready=None):
        if self.push is None:
            # Construct the PUSH in its actual owner (stage compute) thread.
            self.push = self.context.socket(zmq.PUSH)
            self.push.setsockopt(zmq.LINGER, 1000)
            self.push.setsockopt(zmq.SNDTIMEO, 1000)
            self.push.connect(self.endpoint)
        if tensor is None:
            self.push.send_json(header)
            return
        shape = tuple(tensor.shape)
        if shape not in self.allowed_shapes or tensor.dtype != self.dtype:
            raise ValueError(f"Unexpected VAE send tensor {shape}/{tensor.dtype}")
        slot = self.slots[self.counter % 2]
        waited_at = time.perf_counter()
        slot.acquire(self.stopped)
        slot_wait_ms = (time.perf_counter() - waited_at) * 1000
        if slot.tensor is None or tuple(slot.tensor.shape) != shape:
            slot.tensor = torch.empty(shape, device=self.device, dtype=self.dtype)
        if ready is None:
            ready = torch.cuda.Event()
            ready.record()
        self.push.send_json(dict(header, shape=list(shape)))
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            transfer_start = torch.cuda.Event(enable_timing=True)
            transfer_start.record()
            slot.tensor.copy_(tensor)
            tensor.record_stream(self.stream)
            dist.isend(slot.tensor, dst=self.dst, group=self.group).wait()
            done = torch.cuda.Event(enable_timing=True)
            done.record()
        slot.release(done)
        self.timings.append((transfer_start, done, slot_wait_ms))
        self.counter += 1
        return done

    def close_sender(self):
        for slot in self.slots:
            if slot.done is not None:
                slot.done.synchronize()
        if self.push is not None:
            self.push.close()
