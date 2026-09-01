# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
    DiffusionServer,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
    _EXCLUDE_FIELDS,
    SchedulerDisaggMixin,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    TransferMsgType,
    TransferReleaseRealtimeSessionMsg,
    decode_transfer_msg,
    encode_transfer_msg,
)


class _RecordingSocket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, flags):
        self.sent.append((frames, flags))


class _RecordingWorker:
    def __init__(self):
        self.released = []

    def release_realtime_session(self, session_id):
        self.released.append(session_id)


def _make_scheduler():
    scheduler = SchedulerDisaggMixin.__new__(SchedulerDisaggMixin)
    scheduler._disagg_role = RoleType.DENOISER
    scheduler.worker = _RecordingWorker()
    return scheduler


def test_realtime_session_release_uses_transfer_protocol_namespace():
    frames = encode_transfer_msg(
        TransferReleaseRealtimeSessionMsg(realtime_session_id="session-1")
    )

    assert decode_transfer_msg(frames) == {
        "msg_type": "transfer_release_realtime_session",
        "realtime_session_id": "session-1",
    }
    assert (
        TransferMsgType.RELEASE_REALTIME_SESSION
        == "transfer_release_realtime_session"
    )


def test_disagg_request_transfers_session_id_but_not_live_session_state():
    assert "session" in _EXCLUDE_FIELDS
    assert "realtime_session_id" not in _EXCLUDE_FIELDS


def test_rank_zero_transfer_dispatch_releases_role_local_session():
    scheduler = _make_scheduler()
    frames = encode_transfer_msg(
        TransferReleaseRealtimeSessionMsg(realtime_session_id="session-1")
    )

    scheduler._handle_transfer_msg(frames)

    assert scheduler.worker.released == ["session-1"]


def test_non_rank_zero_transfer_dispatch_releases_role_local_session():
    scheduler = _make_scheduler()
    frames = encode_transfer_msg(
        TransferReleaseRealtimeSessionMsg(realtime_session_id="session-2")
    )

    scheduler._handle_transfer_non_rank0(frames)

    assert scheduler.worker.released == ["session-2"]


def test_release_without_session_id_is_ignored():
    scheduler = _make_scheduler()

    scheduler._handle_release_realtime_session_msg({"realtime_session_id": ""})

    assert scheduler.worker.released == []


def test_orchestrator_fans_release_out_to_every_stateful_role_instance():
    server = DiffusionServer.__new__(DiffusionServer)
    encoder = [_RecordingSocket()]
    denoisers = [_RecordingSocket(), _RecordingSocket()]
    decoder = [_RecordingSocket()]
    server._encoder_pushes = encoder
    server._denoiser_pushes = denoisers
    server._decoder_pushes = decoder

    server._broadcast_realtime_session_release("session-3")

    sockets = encoder + denoisers + decoder
    assert all(len(socket.sent) == 1 for socket in sockets)
    assert [
        decode_transfer_msg(socket.sent[0][0])["realtime_session_id"]
        for socket in sockets
    ] == ["session-3"] * len(sockets)
