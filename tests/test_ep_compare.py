"""The provider comparison reports measured tails, not accelerator placement."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoptz.engine.runtime.bench import LatencyStats
from autoptz.engine.runtime.inference import EP
from tools.bench import ep_compare


def test_bench_reports_p95_and_cpu_fallback(monkeypatch):
    monkeypatch.setenv("AUTOPTZ_FORCE_EP", "")
    monkeypatch.setenv("AUTOPTZ_PRECISION", "auto")
    session = SimpleNamespace(
        get_providers=lambda: [EP.CPU.value],
        get_inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 4, 4])],
    )
    monkeypatch.setattr(ep_compare, "make_session", lambda _: session)
    feeds_seen = []

    def time_session(actual_session, feeds, *, warmup, runs):
        assert actual_session is session
        assert (warmup, runs) == (5, 20)
        feeds_seen.append(feeds["images"])
        return LatencyStats(20, 2.0, 4.0, 2.5, 500.0)

    monkeypatch.setattr(ep_compare, "time_session", time_session)
    for _ in range(2):
        result = ep_compare._bench_ep("model.onnx", EP.COREML, 20, "auto")
        assert result == {
            "ep": EP.CPU.value,
            "requested": EP.COREML.value,
            "mean_ms": 2.5,
            "p50_ms": 2.0,
            "p95_ms": 4.0,
            "fps": 400.0,
        }
    np.testing.assert_array_equal(*feeds_seen)


def test_rejects_zero_runs(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ep_compare", "--runs", "0"])
    with pytest.raises(SystemExit, match="2"):
        ep_compare.main()


def test_reports_inference_failure(monkeypatch):
    monkeypatch.setenv("AUTOPTZ_FORCE_EP", "")
    monkeypatch.setenv("AUTOPTZ_PRECISION", "auto")
    session = SimpleNamespace(
        get_providers=lambda: [EP.COREML.value],
        get_inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 4, 4])],
    )
    monkeypatch.setattr(ep_compare, "make_session", lambda _: session)

    def fail(*args, **kwargs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(ep_compare, "time_session", fail)
    result = ep_compare._bench_ep("model.onnx", EP.COREML, 20, "auto")
    assert result["error"] == "RuntimeError: forward failed"


def test_failed_provider_makes_command_fail(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["ep_compare", "--model", "model.onnx"])
    monkeypatch.setattr(ep_compare, "_resolve_model", lambda _: "model.onnx")
    monkeypatch.setattr(ep_compare.ort, "get_available_providers", lambda: [EP.CPU.value])
    monkeypatch.setattr(ep_compare, "_bench_ep", lambda *args: {"error": "forward failed"})
    assert ep_compare.main() == 1
    assert "forward failed" in capsys.readouterr().out


def test_table_labels_configured_provider_not_ane(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["ep_compare"])
    monkeypatch.setattr(ep_compare, "_resolve_model", lambda _: "model.onnx")
    monkeypatch.setattr(ep_compare.ort, "get_available_providers", lambda: [EP.CPU.value])
    monkeypatch.setattr(
        ep_compare,
        "_bench_ep",
        lambda *_: {
            "requested": EP.CPU.value,
            "ep": EP.CPU.value,
            "mean_ms": 2.5,
            "p50_ms": 2.0,
            "p95_ms": 4.0,
            "fps": 400.0,
        },
    )
    assert ep_compare.main() == 0
    output = capsys.readouterr().out
    assert "configured EP" in output
    assert "p95 ms" in output
    assert "Neural Engine use is unverified" in output
