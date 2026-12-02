"""Exit Qt without re-entering native termination before engine cleanup."""

from __future__ import annotations

import signal
from types import SimpleNamespace

import pytest

from autoptz.ui.app import _install_signal_shutdown


def test_signals_queue_core_exit_without_native_quit(monkeypatch) -> None:
    from PySide6.QtCore import QCoreApplication, QTimer
    from PySide6.QtWidgets import QApplication

    queued, exits = [], []
    monkeypatch.setattr(
        QTimer, "singleShot", lambda delay, callback: queued.append((delay, callback))
    )
    monkeypatch.setattr(QCoreApplication, "exit", lambda code: exits.append(code))
    monkeypatch.setattr(QApplication, "quit", lambda: pytest.fail("native quit must not run"))
    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)
    try:
        _install_signal_shutdown()
        term = signal.getsignal(signal.SIGTERM)
        sigint = signal.getsignal(signal.SIGINT)
        assert callable(term) and callable(sigint)
        term(signal.SIGTERM, None)
        sigint(signal.SIGINT, None)
        assert exits == [] and len(queued) == 2
        for delay, callback in queued:
            assert delay == 0
            callback()
        assert exits == [0, 0]
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)


@pytest.mark.parametrize("mode", ["about_to_quit", "returned", "raised"])
def test_run_cleans_up_once_before_native_teardown(qapp, monkeypatch, tmp_path, mode) -> None:
    from PySide6.QtWidgets import QApplication

    from autoptz.config import store as store_module
    from autoptz.ui import app as app_module
    from autoptz.ui.engine_client import EngineClient
    from autoptz.ui.frames import ShmFrameSource

    store = store_module.ConfigStore(tmp_path / "shutdown.sqlite", debounce_s=0)
    store.set_setting("engine_autostart", False)
    events = []
    close_store = store.close

    def close():
        events.append("close_store")
        close_store()

    monkeypatch.setattr(store, "close", close)
    monkeypatch.setattr(store_module, "ConfigStore", lambda: store)
    monkeypatch.setattr(EngineClient, "stopEngine", lambda self: events.append("stop_engine"))
    monkeypatch.setattr(ShmFrameSource, "detach_all", lambda self: events.append("detach_frames"))
    window = SimpleNamespace(
        show=lambda: None,
        isMinimized=lambda: False,
        showNormal=lambda: None,
        raise_=lambda: None,
        activateWindow=lambda: None,
    )
    monkeypatch.setattr(app_module, "_build_main_window", lambda *a, **kw: window)
    monkeypatch.setattr(app_module, "_install_signal_shutdown", lambda: None)
    monkeypatch.setattr(QApplication, "processEvents", lambda *a, **kw: None)

    def run_loop(self):
        if mode == "about_to_quit":
            qapp.aboutToQuit.emit()
            assert events == ["stop_engine", "close_store", "detach_frames"]
            qapp.aboutToQuit.emit()
        elif mode == "raised":
            raise RuntimeError("event loop failed")
        return 0

    monkeypatch.setattr(QApplication, "exec", run_loop)
    if mode == "raised":
        with pytest.raises(RuntimeError, match="event loop failed"):
            app_module.run([])
    else:
        assert app_module.run([]) == 0
    assert events == ["stop_engine", "close_store", "detach_frames"]
