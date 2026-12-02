"""Packaging regression tests for the macOS ARM64 advanced tracker."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoptz import _tracking_selftest

ROOT = Path(__file__).resolve().parents[1]


def test_arm64_build_enables_and_checks_advanced_tracking() -> None:
    script = (ROOT / "packaging" / "build_macos.sh").read_text(encoding="utf-8")
    assert 'if [[ "${ARCH}" == "arm64" ]]' in script
    assert "INSTALL_ARGS+=(--with-tracking)" in script
    assert '"${PY}" -m autoptz --check-tracking' in script
    assert '"${APP}/Contents/MacOS/AutoPTZ" --check-tracking' in script


def test_build_does_not_skip_required_preflight_with_skip_install() -> None:
    script = (ROOT / "packaging" / "build_macos.sh").read_text(encoding="utf-8")
    assert script.index("SKIP_INSTALL:-0") < script.index('"${PY}" -m autoptz --check-tracking')


def test_spec_collects_torchvision_native_extensions_without_flattening():
    tree = ast.parse((ROOT / "packaging" / "autoptz.spec").read_text(encoding="utf-8"))
    calls = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "binaries"
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "collect_dynamic_libs"
        and node.value.args
        and isinstance(node.value.args[0], ast.Constant)
        and node.value.args[0].value == "torchvision"
    ]
    assert len(calls) == 1
    options = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}
    assert "destdir" not in options
    for name in (
        "_C.so",
        "_C_stable.so",
        "image_stable.so",
        "_C.pyd",
        "a.dll",
        "a.dylib",
        "a.so.1",
    ):
        assert any(fnmatchcase(name, pattern) for pattern in options["search_patterns"])


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="POSIX build script")
def test_build_rejects_mismatched_python_before_install(tmp_path):
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\necho wrong_arch\n")
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "packaging" / "build_macos.sh")],
        env={
            **os.environ,
            "VENV": str(venv),
            "AUTOPTZ_MACOS_TRACKING": "0",
            "MACOS_SIGN_REQUIRED": "0",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "does not match host" in result.stderr
    assert "Installing dependencies" not in result.stdout


def test_tracking_preflight_returns_failure_when_torch_is_missing(monkeypatch) -> None:
    import importlib

    original = importlib.import_module

    def reject_torch(name: str, *args, **kwargs):
        missing_modules = {
            "torch",
            "boxmot",
            "boxmot.trackers",
            "boxmot.reid",
            "boxmot.appearance.reid_auto_backend",
        }
        if name in missing_modules:
            raise ImportError("simulated missing optional tracking stack")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", reject_torch)
    result = _tracking_selftest.check_tracking_runtime()
    assert result["ok"] is False
    assert any("PyTorch import failed" in error for error in result["errors"])
    assert any("BoxMOT import failed" in error for error in result["errors"])
    assert result["neural_engine_verified"] is False
    assert result["reid_weights_tested"] is False


def test_tracking_preflight_cli_exit_code(monkeypatch, capsys) -> None:
    import json

    monkeypatch.setattr(
        _tracking_selftest,
        "check_tracking_runtime",
        lambda **kwargs: {"ok": False, "errors": ["failed"]},
    )
    assert _tracking_selftest.run_tracking_preflight() == 1
    output = json.loads(capsys.readouterr().out)
    assert output["errors"] == ["failed"]


@pytest.fixture
def importable_tracking(monkeypatch):
    import importlib

    from autoptz.engine.pipeline import track

    original = importlib.import_module
    modules = {
        "torch": SimpleNamespace(__version__="test", backends=SimpleNamespace(mps=None)),
        "boxmot": SimpleNamespace(__version__="18.0.0"),
        "boxmot.trackers": SimpleNamespace(BotSort=object, ByteTrack=object, DeepOcSort=object),
        "boxmot.reid": SimpleNamespace(ReID=object),
    }
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: modules[name] if name in modules else original(name, *a, **kw),
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "19.0.0")
    monkeypatch.setattr(
        track,
        "Tracker",
        lambda **kw: SimpleNamespace(backend_name="botsort", update=lambda *a, **kw: None),
    )


def test_import_only_preflight_does_not_claim_inference(importable_tracking):
    result = _tracking_selftest.check_tracking_runtime()
    assert result["ok"]
    assert result["boxmot_version"] == "19.0.0"
    assert result["boxmot_module_version"] == "18.0.0"
    assert not result["reid_weights_tested"]
    assert not result["neural_engine_verified"]


def test_preflight_reports_reid_import_failure_reason(importable_tracking, monkeypatch):
    import importlib

    original = importlib.import_module

    def fail_reid(name, *args, **kwargs):
        if name in {"boxmot.reid", "boxmot.appearance.reid_auto_backend"}:
            raise RuntimeError("missing torchvision native operator")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fail_reid)
    result = _tracking_selftest.check_tracking_runtime()
    assert not result["ok"]
    assert "missing torchvision native operator" in result["errors"][0]


def test_real_preflight_rejects_missing_weights(importable_tracking, tmp_path):
    result = _tracking_selftest.check_tracking_runtime(tmp_path / "missing.pt")
    assert not result["ok"]
    assert not result["reid_weights_tested"]
    assert "Local ReID weights do not exist" in result["errors"][0]


@pytest.mark.parametrize("valid", [True, False])
def test_real_preflight_requires_valid_forward(importable_tracking, monkeypatch, tmp_path, valid):
    from autoptz.engine.pipeline import reid

    weights = tmp_path / "osnet_x0_25_msmt17.pt"
    weights.touch()
    features = np.ones((1, 512), dtype=np.float32) / np.sqrt(512) if valid else np.empty((0, 0))
    backend = SimpleNamespace(
        available=True,
        requested_device="mps",
        effective_device="cpu",
        fallback_reason="MPS forward failed",
        last_error=None,
        embed=lambda *args: features,
    )
    monkeypatch.setattr(reid, "BodyReID", lambda **kwargs: backend)
    result = _tracking_selftest.check_tracking_runtime(weights)
    assert result["ok"] is valid
    assert result["reid_weights_tested"] is valid
    assert result["reid_requested_device"] == "mps"
    assert result["reid_effective_device"] == "cpu"
    assert result["reid_fallback_reason"] == "MPS forward failed"
    assert not result["neural_engine_verified"]


def test_reid_weights_cli_requires_preflight(monkeypatch, capsys):
    from autoptz.__main__ import main

    monkeypatch.setattr("sys.argv", ["autoptz", "--reid-weights", "model.pt"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "requires --check-tracking" in capsys.readouterr().err
