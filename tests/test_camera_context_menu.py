"""CameraWall / CameraTile context-menu gating (offscreen).

The normal app keeps the right-click tile context menu; AutoPTZ Mark disables it
(``context_menu_enabled=False``) so a demo viewer can't remove cameras or change
targets via the menu.  These tests construct the widgets offscreen and assert the
flag both threads through the wall to its tiles AND suppresses the menu.
Real QActions also exercise target commands through the worker and back as telemetry.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def qtapp():
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _client_with_camera(qtapp):
    from autoptz.benchmark.runner import _add_synthetic_camera
    from autoptz.ui.engine_client import EngineClient

    client = EngineClient()
    cid = _add_synthetic_camera(client, 0)
    return client, cid


def _tile(qtapp, *, context_menu_enabled: bool):
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.camera_tile import CameraTile

    client, cid = _client_with_camera(qtapp)
    return CameraTile(cid, client, ShmFrameSource(), context_menu_enabled=context_menu_enabled)


def test_tile_context_menu_enabled_by_default(qtapp) -> None:
    tile = _tile(qtapp, context_menu_enabled=True)
    assert tile._context_menu_enabled is True
    tile.deleteLater()


def test_tile_context_menu_disabled_suppresses_menu(qtapp, monkeypatch) -> None:
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QMenu

    tile = _tile(qtapp, context_menu_enabled=False)
    assert tile._context_menu_enabled is False

    # A disabled menu must never be exec'd — patch QMenu.exec to record any attempt.
    execs: list[object] = []
    monkeypatch.setattr(QMenu, "exec", lambda self, *a, **k: execs.append(self))

    from PySide6.QtCore import QPoint

    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(5, 5))
    tile.contextMenuEvent(event)
    assert execs == []  # no menu shown when disabled
    tile.deleteLater()


def test_wall_threads_flag_to_tiles(qtapp) -> None:
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.camera_wall import CameraWall

    client, _cid = _client_with_camera(qtapp)
    wall = CameraWall(client, ShmFrameSource(), context_menu_enabled=False)
    assert wall._context_menu_enabled is False
    # Every constructed tile inherits the wall's flag.
    assert wall._tiles
    assert all(t._context_menu_enabled is False for t in wall._tiles.values())
    wall.deleteLater()


def test_wall_context_menu_enabled_by_default(qtapp) -> None:
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.camera_wall import CameraWall

    client, _cid = _client_with_camera(qtapp)
    wall = CameraWall(client, ShmFrameSource())
    assert wall._context_menu_enabled is True
    assert all(t._context_menu_enabled is True for t in wall._tiles.values())
    wall.deleteLater()


@pytest.mark.parametrize("action", ["Set Target", "Set Target and Track"])
def test_target_menu_reaches_worker_and_returns_telemetry(qtapp, monkeypatch, action) -> None:
    from PySide6.QtCore import QPoint, QPointF, QRectF
    from PySide6.QtGui import QContextMenuEvent, QImage
    from PySide6.QtWidgets import QMenu

    from autoptz.benchmark.runner import _add_synthetic_camera
    from autoptz.config.models import PTZConfig, TargetConfig, TrackingConfig
    from autoptz.engine.camera_worker import CameraWorker
    from autoptz.engine.runtime.messages import BBox, CmdKind, HealthState, TrackInfo
    from autoptz.engine.supervisor import Supervisor
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.camera_tile import CameraTile

    client, cid = _client_with_camera(qtapp)
    other_cid = _add_synthetic_camera(client, 1)
    rec = client.get_camera(cid)
    rec.camera_config = rec.camera_config.model_copy(
        update={
            "target": TargetConfig(mode="off"),
            "tracking": TrackingConfig(tracking_mode="stable"),
            "ptz": PTZConfig(backend="digital"),
        }
    )
    worker = CameraWorker(cid, rec.camera_config, client.push_telemetry)
    worker.set_features({"face_recognition": False, "pose": False, "reid": False})
    worker._frame_w, worker._frame_h = 1920, 1080
    supervisor = Supervisor(client, store=None)
    supervisor._workers[cid] = worker
    tracks = [
        TrackInfo(track_id=1, bbox=BBox(x1=192, y1=270, x2=576, y2=810)),
        TrackInfo(track_id=7, bbox=BBox(x1=1152, y1=270, x2=1536, y2=810)),
    ]

    def publish():
        worker._sync_target_flags(tracks)
        worker._emit_telemetry(tracks=tracks, health=HealthState.OK, last_error=None)
        return client.get_camera(cid).telemetry

    def apply_commands():
        commands = client.drain_commands()
        assert all(cmd.camera_id == cid and cmd.camera_id != other_cid for cmd in commands)
        for cmd in commands:
            supervisor._route(cmd)
        worker._drain_commands()
        return commands

    assert publish().tracking_status.state == "idle"
    frames = ShmFrameSource()
    image = QImage(1920, 1080, QImage.Format.Format_RGB32)
    image.fill(0)
    monkeypatch.setattr(frames, "latest_qimage", lambda _: image)
    monkeypatch.setattr(frames, "has_new_frame", lambda _: False)
    tile = CameraTile(cid, client, frames)
    selected_action = [action]

    class ActionMenu(QMenu):
        def exec(self, *_):
            matching = [item for item in self.actions() if item.text() == selected_action[0]]
            assert len(matching) == 1
            matching[0].trigger()
            return matching[0]

    monkeypatch.setattr("autoptz.ui.widgets.camera_tile.QMenu", ActionMenu)

    def open_menu():
        pos = QPoint(450, 240)
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, tile.mapToGlobal(pos))
        qtapp.sendEvent(tile, event)

    tile.resize(640, 480)
    tile.show()
    try:
        qtapp.processEvents()
        tile.grab()
        assert tile._painted_rect == QRectF(0, 60, 640, 360)
        assert tile._hit_test_track(QPointF(450, 30)) == (None, False)
        open_menu()
        should_track = action == "Set Target and Track"
        commands = apply_commands()
        expected = [CmdKind.SET_TARGET]
        if should_track:
            expected.append(CmdKind.ENABLE_TRACKING)
            assert commands[1].enabled is True
        assert [cmd.kind for cmd in commands] == expected
        assert commands[0].track_id == 7
        assert rec.camera_config.target.mode == "manual"
        assert worker._target_track_id == 7
        assert worker._tracking_enabled is should_track
        telemetry = publish()
        assert [track.track_id for track in telemetry.tracks if track.is_target] == [7]
        assert telemetry.tracking_status.state == "locked"
        assert telemetry.tracking_status.action == ("tracking" if should_track else "paused")

        if should_track:
            selected_action[0] = "Stop Tracking"
            open_menu()
            commands = apply_commands()
            assert len(commands) == 1 and commands[0].enabled is False
            assert publish().tracking_status.action == "paused"
            assert worker._target_track_id == 7

        selected_action[0] = "Clear"
        open_menu()
        assert [cmd.kind for cmd in apply_commands()] == [
            CmdKind.ENABLE_TRACKING,
            CmdKind.SET_TARGET,
            CmdKind.SET_TARGET_IDENTITY,
        ]
        assert worker._target_track_id is None and worker._target_identity_id is None
        assert worker._tracking_enabled is False
        telemetry = publish()
        assert telemetry.tracking_status.state == "idle"
        assert not any(track.is_target for track in telemetry.tracks)
        assert worker._ptz_backend is None
    finally:
        tile.close()
        tile.deleteLater()
