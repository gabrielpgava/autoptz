"""Packaging preflight for the optional BoxMOT / appearance-tracking runtime.

This is intentionally separate from the foundation selftest. ARM64 release
builds must fail instead of silently shipping only the lightweight IoU tracker.
No camera, network access or UI is required here. Real OSNet inference is
opt-in via an existing local weights file; the default remains import-only.

Successful import/initialization does NOT prove that a downloaded ReID model
can run, or that any Core ML graph uses the Neural Engine.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any


def check_tracking_runtime(reid_weights: Path | None = None) -> dict[str, Any]:
    """Inspect the real runtime with no downloads or camera access."""
    report: dict[str, Any] = {
        "platform": sys.platform,
        "architecture": platform.machine(),
        "torch_version": None,
        "mps_available": False,
        "boxmot_version": None,
        "boxmot_module_version": None,
        "tracker_backend": None,
        "reid_api": None,
        "reid_weights_tested": False,
        "reid_weights_path": None,
        "reid_requested_device": None,
        "reid_effective_device": None,
        "reid_fallback_reason": None,
        "reid_embedding_shape": None,
        "reid_inference_ms": None,
        "neural_engine_verified": False,
        "ok": False,
        "errors": [],
    }
    errors: list[str] = []

    try:
        torch = importlib.import_module("torch")
        report["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None:
            report["mps_available"] = bool(mps.is_available())
    except Exception as exc:  # noqa: BLE001 - a preflight must report every failure
        errors.append(f"PyTorch import failed: {type(exc).__name__}: {exc}")

    try:
        boxmot = importlib.import_module("boxmot")
        report["boxmot_module_version"] = str(getattr(boxmot, "__version__", "unknown"))
        try:
            report["boxmot_version"] = importlib.metadata.version("boxmot")
        except importlib.metadata.PackageNotFoundError:
            report["boxmot_version"] = report["boxmot_module_version"]
        trackers = importlib.import_module("boxmot.trackers")
        missing = [
            name for name in ("BotSort", "ByteTrack", "DeepOcSort") if not hasattr(trackers, name)
        ]
        if missing:
            errors.append(f"BoxMOT tracker API missing: {', '.join(missing)}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"BoxMOT import failed: {type(exc).__name__}: {exc}")

    # Match the two ReID APIs that BodyReID supports; checking a module spec is
    # not sufficient because a frozen import can still fail at runtime.
    reid_import_errors: list[str] = []
    for module_name, symbol in (
        ("boxmot.reid", "ReID"),
        ("boxmot.appearance.reid_auto_backend", "ReidAutoBackend"),
    ):
        try:
            module = importlib.import_module(module_name)
            if callable(getattr(module, symbol, None)):
                report["reid_api"] = f"{module_name}.{symbol}"
                break
        except Exception as exc:  # noqa: BLE001 - try the compatible alternate API
            reid_import_errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
            continue
    if report["reid_api"] is None:
        errors.append(
            "No compatible BoxMOT OSNet ReID API could be imported: "
            + "; ".join(reid_import_errors)
        )

    try:
        import numpy as np

        from autoptz.engine.pipeline.detect import BBox, Detection
        from autoptz.engine.pipeline.track import Tracker

        # A simple artificial target confirms that an actual BoT-SORT instance
        # is usable, not only installed. No weights are fetched for this test.
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[40:200, 80:150] = 192
        tracker = Tracker(tracker_type="botsort")
        tracker.update([Detection(BBox(80, 40, 150, 200), conf=0.95)], frame, fps=30.0)
        report["tracker_backend"] = tracker.backend_name
        if tracker.backend_name != "botsort":
            errors.append(f"Expected BoT-SORT, but runtime selected {tracker.backend_name!r}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"BoT-SORT initialization/update failed: {type(exc).__name__}: {exc}")

    if reid_weights is not None:
        weights = reid_weights.expanduser().resolve()
        report["reid_weights_path"] = str(weights)
        try:
            if not weights.is_file():
                raise FileNotFoundError(f"Local ReID weights do not exist: {weights}")
            import numpy as np

            from autoptz.engine.pipeline.reid import BodyReID

            reid = BodyReID(weights=weights)
            report["reid_requested_device"] = reid.requested_device
            report["reid_effective_device"] = reid.effective_device
            report["reid_fallback_reason"] = reid.fallback_reason
            if not reid.available:
                raise RuntimeError(reid.last_error or "OSNet backend unavailable")
            frame = np.full((256, 128, 3), 192, dtype=np.uint8)
            start = time.perf_counter()
            features = reid.embed([(0, 0, 128, 256)], frame)
            report["reid_inference_ms"] = (time.perf_counter() - start) * 1000.0
            report["reid_embedding_shape"] = list(features.shape)
            if (
                features.shape != (1, 512)
                or not np.isfinite(features).all()
                or not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-4)
            ):
                raise RuntimeError(
                    reid.last_error or "Invalid OSNet embedding (expected normalized 1x512)"
                )
            report["reid_weights_tested"] = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"OSNet inference failed: {type(exc).__name__}: {exc}")

    report["errors"] = errors
    report["ok"] = not errors
    return report


def run_tracking_preflight(reid_weights: Path | None = None) -> int:
    """Print machine-readable evidence; return nonzero on degraded runtime."""
    result = check_tracking_runtime(reid_weights=reid_weights)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if result["ok"] else 1
