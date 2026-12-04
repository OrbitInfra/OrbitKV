"""Failed release gates must retain the original error and cleanup evidence."""

import json
import os
import sys
from types import SimpleNamespace

import pytest
import requests

from tests.support import installed_serving


def test_startup_exit_keeps_original_failure_and_cleanup_record(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("not ready")

    monkeypatch.setattr(installed_serving.requests, "get", unavailable)
    with (
        pytest.raises(pytest.fail.Exception, match="failed-engine exited"),
        installed_serving.service(
            [sys.executable, "-c", "raise SystemExit(7)"],
            "http://unused",
            dict(os.environ),
            tmp_path,
            "failed-engine",
        ),
    ):
        pytest.fail("startup exit should not yield a service")
    cleanup = json.loads((tmp_path / "failed-engine-cleanup.json").read_text())
    assert cleanup["exit_code"] == 7
    assert cleanup["errors"] == ["unexpected exit code 7"]
    assert cleanup["primary_failure"]["type"] == "Failed"
    assert not cleanup["remaining_processes"] and not cleanup["forced_kill"]


@pytest.mark.parametrize("body_failure", [True, False])
def test_unexpected_exit_retained_without_masking_body_failure(monkeypatch, tmp_path, body_failure):
    monkeypatch.setattr(
        installed_serving.requests, "get", lambda *args, **kwargs: SimpleNamespace(ok=True)
    )
    error_type = ValueError if body_failure else AssertionError
    message = "output mismatch" if body_failure else "cleanup failed"
    with (
        pytest.raises(error_type, match=message),
        installed_serving.service(
            [sys.executable, "-c", "import time; time.sleep(0.05); raise SystemExit(7)"],
            "http://unused",
            dict(os.environ),
            tmp_path,
            "failed-engine",
        ) as process,
    ):
        process.wait(timeout=5)
        if body_failure:
            raise ValueError("output mismatch")
    cleanup = json.loads((tmp_path / "failed-engine-cleanup.json").read_text())
    assert cleanup["errors"] == ["unexpected exit code 7"]
    if body_failure:
        assert cleanup["primary_failure"] == {"type": "ValueError", "message": "output mismatch"}
    else:
        assert cleanup["primary_failure"] is None
    assert not cleanup["remaining_processes"] and not cleanup["forced_kill"]


@pytest.mark.parametrize(
    "corruption", ["missing_required", "missing_previous", "nonfinite", "negative"]
)
def test_drain_rejects_invalid_or_disappearing_gauges(monkeypatch, corruption):
    idle = dict.fromkeys(installed_serving.REQUIRED_DRAIN_GAUGES, 0)
    snapshots = [{**idle, "orbitkv_ssd_cufile_inflight_batches": pending} for pending in (1, 0)]
    if corruption == "missing_required":
        del snapshots[0]["orbitkv_save_retained_operations"]
    elif corruption == "missing_previous":
        del snapshots[1]["orbitkv_ssd_cufile_inflight_batches"]
    elif corruption == "nonfinite":
        snapshots[0]["orbitkv_query_reserved_bytes"] = float("nan")
    else:
        snapshots[0]["orbitkv_ssd_read_pinned_bytes"] = -1
    values = iter(snapshots)
    monkeypatch.setattr(installed_serving, "fetch_orbitkv_metrics", lambda _: next(values))
    monkeypatch.setattr(installed_serving.time, "sleep", lambda _: None)
    with pytest.raises(AssertionError, match="resource-drain gauges"):
        installed_serving.wait_for_drain(1)


def test_drain_waits_for_peer_and_save_owners_without_unused_route_metrics(monkeypatch):
    idle = dict.fromkeys(installed_serving.REQUIRED_DRAIN_GAUGES, 0)
    retained = {
        "orbitkv_transfer_reserved_bytes": 4096,
        "orbitkv_transfer_completion_outstanding": 1,
        "orbitkv_save_active_operations": 1,
    }
    snapshots = [
        {**idle, **retained},
        *({**idle, name: value} for name, value in retained.items()),
        idle,
    ]
    values = iter(snapshots)
    monkeypatch.setattr(installed_serving, "fetch_orbitkv_metrics", lambda _: next(values))
    monkeypatch.setattr(installed_serving.time, "sleep", lambda _: None)
    assert installed_serving.wait_for_drain(1) is idle


@pytest.mark.parametrize(
    "engine,text,expected",
    [
        ("vllm", "Capturing CUDA graphs (FULL) 100% - Mode: FULL", 0),
        ("vllm", "| 1 | 1 | 0 | NONE | 7 |", 0),
        ("vllm", "| 769 | 769 | 0 | FULL | 9 |", 0),
        ("vllm", "| 1 | 1 | 0 | FULL | 7 |\n| 1 | 2 | 1 | FULL | 8 |", 15),
        ("sglang", 'sglang:cuda_graph_passes_total{mode="prefill_cuda_graph"} 9', 0),
        ("sglang", 'sglang:cuda_graph_passes_total{mode="decode_none"} 9', 0),
        ("sglang", 'sglang:cuda_graph_passes_total{rank="0",mode="decode_cuda_graph"} 7', 7),
        ("sglang", "", 0),
    ],
)
def test_native_decode_graph_observations_distinguish_replays(engine, text, expected):
    assert installed_serving.native_runtime_graph_count(engine, text) == expected


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("value", ["NaN", "+Inf", "-1", "0.5"])
def test_native_decode_graph_rejects_corrupt_counters(engine, value):
    text = (
        f"| 1 | 1 | 0 | FULL | {value} |"
        if engine == "vllm"
        else f'sglang:cuda_graph_passes_total{{mode="decode_cuda_graph"}} {value}'
    )
    with pytest.raises(AssertionError, match="Invalid native graph count"):
        installed_serving.native_runtime_graph_count(engine, text)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_compare_installed_output_requires_exact_generated_token_ids(monkeypatch, engine):
    token_ids = list(range(8))
    choices = [{"text": "same", "logprobs": {"tokens": ["same"] * 8}, "token_ids": token_ids}]
    baseline = (
        {"choices": choices} if engine == "vllm" else {"text": "same", "output_ids": token_ids}
    )
    observed = []

    def respond(url, *, json, timeout):
        observed.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: baseline)

    monkeypatch.setattr(installed_serving.requests, "post", respond)
    installed_serving.compare_output(
        engine, installed_serving.complete(engine, "http://engine", "model", [1]), baseline
    )
    if engine == "vllm":
        assert observed[0]["return_token_ids"] is True
        assert observed[0]["max_tokens"] == len(token_ids)
    else:
        assert observed[0]["sampling_params"]["max_new_tokens"] == len(token_ids)

    def output(ids):
        if engine == "vllm":
            return {"choices": [{**choices[0], "token_ids": ids}]}
        return {"text": baseline["text"], "output_ids": ids}

    with pytest.raises(AssertionError, match="token IDs differ"):
        installed_serving.compare_output(engine, output([*token_ids[:-1], 19]), baseline)
    for ids in (None, [], token_ids[:-1], [False, *token_ids[1:]], [-1, *token_ids[1:]]):
        with pytest.raises(AssertionError, match="generated token IDs"):
            installed_serving.compare_output(engine, output(ids), output(ids))
