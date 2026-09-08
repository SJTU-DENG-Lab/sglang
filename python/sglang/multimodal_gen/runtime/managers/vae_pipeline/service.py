# SPDX-License-Identifier: Apache-2.0
"""One long-lived FIFO decoder stage per process."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import zmq

from sglang.multimodal_gen.runtime.distributed.pipeline_transport import (
    Received,
    TensorChannel,
    bind_endpoint,
    create_pipeline_groups,
)
from sglang.multimodal_gen.runtime.managers.vae_pipeline.profiler import (
    prepare_plan,
)
from sglang.multimodal_gen.runtime.managers.vae_pipeline.request_state import (
    Admission,
    Ticket,
)
from sglang.multimodal_gen.runtime.models.vaes.parallel.pipeline import create_adapter


@dataclass
class Completion:
    ticket: Ticket
    output: torch.Tensor | None = None
    error: str | None = None


class VaePipelineService:
    """Rank zero admits chunks; all ranks run independent FIFO compute workers.

    The caller owns admission acknowledgement: ack(ticket) is called only after
    returning the result (or delivering its error), retaining existing decoder
    capacity until final completion. event_sink must be a non-blocking callback.
    """

    def __init__(
        self,
        vae,
        *,
        rank,
        size,
        device,
        shape,
        dtype,
        model_path,
        cache_dir,
        capacity,
        timeout_s=180,
        event_sink=None,
        partition="profile",
        input_dtype=torch.bfloat16,
    ):
        self.rank, self.size = rank, size
        self.device = torch.device(device)
        self.shape, self.dtype = tuple(shape), dtype
        self.input_dtype = input_dtype
        self.timeout_s = timeout_s
        self._closed = False
        self.events = queue.Queue()
        self.event_sink = event_sink or (
            lambda kind, data: self.events.put((kind, data))
        )
        self.admission = Admission(capacity)
        self.input = queue.Queue(maxsize=capacity + 1)
        self.stopped = threading.Event()
        self.finished = threading.Event()
        self.failed = None
        self.failure_lock = threading.Lock()
        self.cancelled = set()
        self.drains = {}
        self.timing = deque(maxlen=2048)
        self.context = zmq.Context()
        self.groups = create_pipeline_groups(size, timeout_s)
        adapter = create_adapter(vae)
        self.plan, self.profile = prepare_plan(
            adapter,
            shape,
            dtype,
            rank,
            size,
            self.groups,
            model_path,
            cache_dir,
            self.device,
            input_dtype=input_dtype,
        )
        if partition == "equal":
            from sglang.multimodal_gen.runtime.managers.vae_pipeline.plan import (
                PartitionPlan,
            )

            n = len(adapter.units)
            cuts = tuple(n * i // size for i in range(size + 1))
            times = tuple(
                sum(self.profile["unit_ms"][cuts[i] : cuts[i + 1]])
                + (self.profile["prelude_ms"] if i == 0 else 0)
                + (
                    self.profile["epilogue_ms"] + self.profile["return_ms"]
                    if i == size - 1
                    else self.profile["boundary_ms"][i][cuts[i + 1]]
                )
                for i in range(size)
            )
            self.plan = PartitionPlan(cuts, times)
            self.plan.validate(n, size)
        elif partition != "profile":
            raise ValueError("Unknown VAE partition mode")
        self.shard = adapter.shard(
            self.plan.cuts[rank],
            self.plan.cuts[rank + 1],
            first=rank == 0,
            last=rank == size - 1,
        )
        self.shard.eval()
        # No adapter/full-model reference is retained after construction.
        self._warm_shard()
        self.clock = torch.cuda.Event(enable_timing=True)
        self.clock.record()
        self.clock.synchronize()
        self.clock_wall = time.perf_counter()
        cpu, edge_groups, result_group = self.groups

        endpoints = [None] * (size + 1)
        sockets = {}
        for i in range(size - 1):
            if rank == i + 1:
                sockets[i], endpoints[i] = bind_endpoint(self.context)
        if size > 1 and rank == 0:
            sockets[size - 1], endpoints[size - 1] = bind_endpoint(self.context)
        if rank == 0:
            self.failure_socket, endpoints[size] = bind_endpoint(self.context)
        for i in range(size - 1):
            value = [endpoints[i]]
            dist.broadcast_object_list(value, src=i + 1, group=cpu)
            endpoints[i] = value[0]
        for i in (size - 1, size):
            value = [endpoints[i]]
            dist.broadcast_object_list(value, src=0, group=cpu)
            endpoints[i] = value[0]
        self.failure_endpoint = endpoints[size]
        self.incoming = None
        self.outgoing = None
        self.result_channel = None
        for i in range(size - 1):
            if rank not in (i, i + 1):
                continue
            cut = self.plan.cuts[i + 1]
            channel = TensorChannel(
                context=self.context,
                endpoint=endpoints[i],
                socket=sockets.get(i),
                src=i,
                dst=i + 1,
                group=edge_groups[i],
                rank=rank,
                device=self.device,
                stopped=self.stopped,
                fail=self._fail,
                allowed_shapes=[
                    self.profile["shapes"][mode][cut] for mode in ("first", "steady")
                ],
                dtype=dtype,
            )
            if rank == i:
                self.outgoing = channel
            else:
                self.incoming = channel
        if size > 1 and rank in (0, size - 1):
            self.result_channel = TensorChannel(
                context=self.context,
                endpoint=endpoints[size - 1],
                socket=sockets.get(size - 1),
                src=size - 1,
                dst=0,
                group=result_group,
                rank=rank,
                device=self.device,
                stopped=self.stopped,
                fail=self._fail,
                allowed_shapes=[
                    self.profile["shapes"][mode][-1] for mode in ("first", "steady")
                ],
                dtype=torch.float32,
            )
        self.result_items = (
            queue.Queue(maxsize=2)
            if size == 1
            else (self.result_channel.items if rank == 0 else None)
        )
        if self.incoming:
            self.incoming.start_receiver()
        if self.result_channel and rank == 0:
            self.result_channel.start_receiver()
        self.compute_thread = threading.Thread(
            target=self._compute_loop, daemon=True, name=f"vae-stage-{rank}"
        )
        self.compute_thread.start()
        self.collector = None
        self.monitor = None
        if rank == 0:
            self.collector = threading.Thread(
                target=self._collect_loop, daemon=True, name="vae-results"
            )
            self.collector.start()
            self.monitor = threading.Thread(
                target=self._monitor_failures, daemon=True, name="vae-failures"
            )
            self.monitor.start()

    @torch.inference_mode()
    def _warm_shard(self):
        start = self.plan.cuts[self.rank]
        for i in range(3):
            first = i == 0
            shape = self.profile["shapes"]["first" if first else "steady"][start]
            x = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.shard.run_frame(x, first=first)
        torch.cuda.synchronize(self.device)
        self.shard.reset()

    def _emit(self, kind, data):
        self.event_sink(kind, data)

    def try_submit(self, req, load_event=None):
        """Borrow immutable req.latents until completion.

        input_consumed releases the external transfer-pool lease after its
        copy into req.latents. It does not permit overwriting req.latents.
        """
        if self.rank != 0:
            raise RuntimeError("Only VAE rank zero accepts requests")
        if not isinstance(req.latents, torch.Tensor):
            raise TypeError("Async VAE requires a latent tensor")
        if tuple(req.latents.shape) != self.shape:
            raise ValueError(
                f"Async VAE expects latent shape {self.shape}, got {tuple(req.latents.shape)}"
            )
        if getattr(req, "return_trajectory_decoded", False):
            raise ValueError("Async VAE v1 does not decode trajectories")
        if getattr(req, "quality", "lossless") != "lossless":
            raise ValueError("Async VAE v1 requires quality=lossless")
        if req.latents.device != self.device:
            raise ValueError(
                f"VAE input must be on {self.device}, got {req.latents.device}"
            )
        if req.latents.dtype != self.input_dtype:
            raise ValueError(
                f"VAE input dtype must match its startup profile: {self.input_dtype}"
            )
        if load_event is None:
            load_event = torch.cuda.Event()
            load_event.record(torch.cuda.current_stream(self.device))
        ticket = self.admission.accept(
            req.realtime_session_id, req.request_id, int(req.block_idx)
        )
        if ticket is None:
            return None
        self.input.put_nowait(
            ("chunk", (ticket, req.latents, load_event, time.perf_counter()))
        )
        return ticket

    def ack(self, ticket):
        return self.admission.complete(ticket)

    def drain(self, session_id, *, cancel=False):
        key = self.admission.begin_drain(session_id)
        done = threading.Event()
        if key is None:
            done.set()
            return done
        if key in self.drains:
            return self.drains[key]
        self.drains[key] = done
        if cancel:
            self.cancelled.add(key)
        self.input.put_nowait(
            ("control", {"kind": "drain", "session_id": key[0], "epoch": key[1]})
        )
        return done

    def cancel(self, session_id):
        return self.drain(session_id, cancel=True)

    def _fail(self, exc):
        error = f"VAE stage {self.rank} failed: {exc}"
        with self.failure_lock:
            if self.failed is not None:
                return
            self.failed = error
        if self.rank == 0:
            for ticket in self.admission.fail(error):
                self._emit("completed", Completion(ticket, error=error))
            self._emit("failed", error)
            for event in self.drains.values():
                event.set()
        else:
            try:
                socket = self.context.socket(zmq.PUSH)
                socket.setsockopt(zmq.LINGER, 1000)
                socket.setsockopt(zmq.SNDTIMEO, 1000)
                socket.connect(self.failure_endpoint)
                socket.send_json({"error": error})
                socket.close()
            except (zmq.ZMQError, RuntimeError) as report_error:
                logging.getLogger(__name__).error(
                    "Could not report VAE failure: %s", report_error
                )
        self.stopped.set()
        self.finished.set()

    def _monitor_failures(self):
        try:
            while not self.stopped.is_set():
                if self.failure_socket.poll(100):
                    self._fail(self.failure_socket.recv_json()["error"])
                    return
        finally:
            self.failure_socket.close()

    def _next(self, source):
        while not self.stopped.is_set():
            try:
                return source.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def _send_control(self, header):
        if self.outgoing:
            self.outgoing.send(header)
        elif self.size > 1:
            self.result_channel.send(header)
        else:
            self.result_items.put(Received(header))

    @torch.inference_mode()
    def _compute_loop(self):
        torch.cuda.set_device(self.device)
        stream = torch.cuda.Stream(device=self.device)
        active = None
        try:
            with torch.cuda.stream(stream):
                while not self.stopped.is_set():
                    if self.rank == 0:
                        work = self._next(self.input)
                        if work is None:
                            break
                        kind, data = work
                        if kind == "control":
                            self.shard.reset()
                            active = None
                            self._send_control(data)
                            if data["kind"] == "stop":
                                break
                            continue
                        ticket, latents, load_event, queued_at = data
                        if load_event is not None:
                            # This only waits for this input copy, never all GPUs.
                            load_event.synchronize()
                        self._emit("input_consumed", ticket)
                        key = (ticket.session_id, ticket.epoch)
                        if active != key:
                            self.shard.reset()
                            active = key
                        x = self.shard.prelude(latents)
                        for f in range(self.shape[2]):
                            header = {
                                "kind": "frame",
                                **asdict(ticket),
                                "frame_idx": f,
                                "first": ticket.chunk_idx == 0 and f == 0,
                                "queue_time_s": queued_at,
                            }
                            self._run_frame(x[:, :, f : f + 1], header)
                    else:
                        item = self._next(self.incoming.items)
                        if item is None:
                            break
                        header = item.header
                        if header["kind"] != "frame":
                            self.shard.reset()
                            active = None
                            self._send_control(header)
                            if header["kind"] == "stop":
                                break
                            continue
                        key = (header["session_id"], header["epoch"])
                        if active != key:
                            self.shard.reset()
                            active = key
                        header["queue_time_s"] = item.enqueued_at
                        stream.wait_event(item.ready)
                        self._run_frame(item.tensor, header, item.release)
            target = self.outgoing or (
                self.result_channel if self.rank == self.size - 1 else None
            )
            if target:
                target.close_sender()
            if self.rank != 0:
                self.finished.set()
        except Exception as exc:  # noqa: BLE001 -- worker thread must report every failure
            self._fail(exc)

    def _run_frame(self, x, header, release=None):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        h = self.shard.run_frame(x, first=header["first"])
        if self.rank == self.size - 1:
            h = self.shard.epilogue(h)
        end.record()
        self.timing.append((dict(header), start, end))
        target = self.outgoing or (self.result_channel if self.size > 1 else None)
        if target:
            sent = target.send(header, h, end)
            if release:
                release(sent)
        else:
            while not self.stopped.is_set():
                try:
                    self.result_items.put(Received(header, h, end), timeout=0.1)
                    break
                except queue.Full:
                    pass

    @torch.inference_mode()
    def _collect_loop(self):
        torch.cuda.set_device(self.device)
        stream = torch.cuda.Stream(device=self.device)
        parts = []
        current = None
        try:
            with torch.cuda.stream(stream):
                while not self.stopped.is_set():
                    item = self._next(self.result_items)
                    if item is None:
                        return
                    header = item.header
                    if header["kind"] == "stop":
                        self.finished.set()
                        return
                    if header["kind"] == "drain":
                        key = (header["session_id"], header["epoch"])
                        # The scheduler acknowledges tickets before releasing the session.
                        self._emit("drained", key)
                        continue
                    ticket = Ticket(
                        **{
                            k: header[k]
                            for k in ("session_id", "epoch", "request_id", "chunk_idx")
                        }
                    )
                    if header["frame_idx"] == 0:
                        if parts:
                            raise RuntimeError("Interleaved VAE chunk outputs")
                        current = ticket
                    if ticket != current or header["frame_idx"] != len(parts):
                        raise RuntimeError("Out-of-order VAE frame completion")
                    stream.wait_event(item.ready)
                    # Decouple the returned tensor from the reusable receive slot.
                    output = item.tensor.clone()
                    copied = torch.cuda.Event()
                    copied.record()
                    if item.release:
                        item.release(copied)
                    parts.append(output)
                    if len(parts) == self.shape[2]:
                        output = torch.cat(parts, dim=2)
                        complete = torch.cuda.Event()
                        complete.record()
                        complete.synchronize()
                        error = (
                            "VAE session cancelled"
                            if (ticket.session_id, ticket.epoch) in self.cancelled
                            else None
                        )
                        self._emit(
                            "completed",
                            Completion(ticket, None if error else output, error),
                        )
                        parts = []
                        current = None
        except Exception as exc:  # noqa: BLE001 -- worker thread must report every failure
            self._fail(exc)

    def finish_drain(self, key):
        self.admission.finish_drain(*key)
        self.cancelled.discard(key)
        event = self.drains.pop(key, None)
        if event:
            event.set()

    def metrics(self):
        rows = []
        for header, start, end in list(self.timing):
            if end.query():
                rows.append(
                    {
                        "stage": self.rank,
                        "session_id": header["session_id"],
                        "chunk_idx": header["chunk_idx"],
                        "frame_idx": header["frame_idx"],
                        "start_s": self.clock_wall
                        + self.clock.elapsed_time(start) / 1000,
                        "end_s": self.clock_wall + self.clock.elapsed_time(end) / 1000,
                        "compute_ms": start.elapsed_time(end),
                        "queue_wait_ms": max(
                            0.0,
                            (
                                self.clock_wall
                                + self.clock.elapsed_time(start) / 1000
                                - header.get("queue_time_s", self.clock_wall)
                            )
                            * 1000,
                        ),
                    }
                )
        channel = self.outgoing or (
            self.result_channel if self.rank == self.size - 1 else None
        )
        transfers = (
            []
            if channel is None
            else [
                {"transfer_ms": start.elapsed_time(end), "slot_wait_ms": waited}
                for start, end, waited in list(channel.timings)
                if end.query()
            ]
        )
        return {
            "transfers": transfers,
            "rank": self.rank,
            "cuts": list(self.plan.cuts),
            "predicted_stage_ms": list(self.plan.stage_ms),
            "events": rows,
            "memory_allocated": torch.cuda.memory_allocated(self.device),
            "peak_memory": torch.cuda.max_memory_allocated(self.device),
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.rank == 0 and not self.stopped.is_set():
            self.input.put(("control", {"kind": "stop"}), timeout=self.timeout_s)
        if not self.finished.wait(self.timeout_s):
            self._fail("timeout draining VAE pipeline")
        self.stopped.set()
        for thread in (
            self.compute_thread,
            self.collector,
            self.monitor,
            self.incoming.thread if self.incoming else None,
            self.result_channel.thread
            if self.result_channel and self.rank == 0
            else None,
        ):
            if thread:
                thread.join(timeout=2)
        # NCCL groups are destroyed by the owning worker after all stage threads exit.
        # Do not destroy the context while a failed NCCL thread may still own a socket.
        if not self.failed:
            self.context.destroy(linger=0)
