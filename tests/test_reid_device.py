"""ReID device auto-selection.

OSNet ReID was pinned to ``device="cpu"`` — a major per-frame cost on Macs that
also stalled the inference thread via the GIL. It should prefer the platform GPU
(Apple ``mps`` / CUDA) and fall back to CPU, so the appearance pass gets off the
CPU where possible.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autoptz.engine.pipeline.reid import BodyReID, _best_reid_device, _pick_device


class TestPickDevice:
    def test_prefers_mps(self):
        assert _pick_device(has_mps=True, has_cuda=False) == "mps"

    def test_prefers_cuda_when_no_mps(self):
        assert _pick_device(has_mps=False, has_cuda=True) == "cuda"

    def test_mps_wins_over_cuda(self):
        assert _pick_device(has_mps=True, has_cuda=True) == "mps"

    def test_cpu_when_nothing(self):
        assert _pick_device(has_mps=False, has_cuda=False) == "cpu"


class TestBestReidDevice:
    def test_returns_a_valid_device(self):
        assert _best_reid_device() in {"mps", "cuda", "cpu"}

    def test_env_override_forces_device(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_REID_DEVICE", "cpu")
        assert _best_reid_device() == "cpu"

    def test_env_override_ignores_garbage(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_REID_DEVICE", "banana")
        assert _best_reid_device() in {"mps", "cuda", "cpu"}


@pytest.fixture
def fake_osnet(monkeypatch, tmp_path):
    weights = tmp_path / "osnet_x0_25_msmt17.pt"
    weights.touch()
    calls = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=lambda value: value))

    def install(forward, *, effective_device=None):
        class ReID:
            def __init__(self, *, weights, device, half):
                assert weights.is_absolute()
                assert half is False
                self.device = device
                tensor = SimpleNamespace(device=effective_device or device)
                self.model = SimpleNamespace(
                    model=SimpleNamespace(parameters=lambda: iter([tensor])), weights=weights
                )

            def __call__(self, frame, *, boxes):
                calls.append(self.device)
                assert frame.shape == (256, 128, 3)
                assert boxes.shape == (1, 4)
                return forward(self.device)

        monkeypatch.setitem(sys.modules, "boxmot.reid", SimpleNamespace(ReID=ReID))

    return weights, calls, install


def test_mps_forward_failure_falls_back_to_cpu(fake_osnet):
    weights, calls, install = fake_osnet

    def forward(device):
        if device == "mps":
            raise RuntimeError("unsupported MPS operation")
        return np.ones((1, 512), dtype=np.float32)

    install(forward)
    reid = BodyReID(weights, device="mps")
    assert reid.available
    assert calls == ["mps", "cpu"]
    assert reid.requested_device == "mps"
    assert reid.effective_device == "cpu"
    assert "unsupported MPS operation" in reid.fallback_reason
    assert reid.last_error is None


def test_both_device_forwards_fail_without_claiming_available(fake_osnet):
    weights, calls, install = fake_osnet

    def forward(device):
        raise RuntimeError(f"{device} forward failed")

    install(forward)
    reid = BodyReID(weights, device="mps")
    assert calls == ["mps", "cpu"]
    assert not reid.available
    assert reid.effective_device is None
    assert "cpu forward failed" in reid.last_error


@pytest.mark.parametrize(
    "features",
    [np.zeros((1, 512)), np.full((1, 512), np.nan), np.ones((2, 512)), np.ones((1, 1, 512))],
)
def test_invalid_warmup_is_not_available(fake_osnet, features):
    weights, _, install = fake_osnet
    install(lambda _: features)
    assert not BodyReID(weights, device="cpu").available


def test_reports_parameter_device_not_requested_device(fake_osnet):
    weights, _, install = fake_osnet
    install(lambda _: np.ones((1, 512)), effective_device="cpu")
    reid = BodyReID(weights, device="mps")
    assert reid.available
    assert reid.requested_device == "mps"
    assert reid.effective_device == "cpu"


def test_runtime_forward_failure_disables_backend(fake_osnet):
    weights, _, install = fake_osnet
    install(lambda _: np.ones((1, 512)))
    reid = BodyReID(weights, device="cpu")

    def fail(*args, **kwargs):
        raise RuntimeError("runtime forward failed")

    reid._backend = fail
    assert reid.embed([(0, 0, 128, 256)], np.zeros((256, 128, 3), np.uint8)).size == 0
    assert not reid.available
    assert "runtime forward failed" in reid.last_error


def test_default_weights_use_writable_cache_not_cwd(monkeypatch, tmp_path):
    from autoptz.engine.runtime import models

    cache = tmp_path / "cache"
    other = tmp_path / "unrelated"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setattr(models, "default_manager", lambda: SimpleNamespace(cache_dir=cache))
    seen = []
    monkeypatch.setattr(
        BodyReID, "_init_on_device", lambda _, name, device: seen.append(name) or False
    )
    reid = BodyReID(device="cpu")
    expected = cache / "reid" / "osnet_x0_25_msmt17.pt"
    assert seen == [expected]
    assert reid.weights_path == expected


@pytest.mark.parametrize(
    ("enabled", "mode", "available", "state"),
    [
        (False, "stable", True, "disabled"),
        (True, "responsive", True, "off"),
        (True, "stable", False, "failed"),
        (True, "stable", True, "active"),
    ],
)
def test_reid_service_active_respects_controls(enabled, mode, available, state):
    from autoptz.engine.camera_worker import CameraWorker

    worker = SimpleNamespace(
        _feature=lambda _: enabled, _reid=SimpleNamespace(available=available), _reid_probed=True
    )
    row = CameraWorker._reid_service_row(worker, SimpleNamespace(tracking_mode=mode))
    assert row.state == state
    assert row.active is (state == "active")
