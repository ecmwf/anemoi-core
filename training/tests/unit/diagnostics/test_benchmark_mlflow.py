# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for the MLflow reference lookup of the performance benchmarks."""

import operator
from datetime import date
from types import SimpleNamespace

import pytest

from anemoi.training.diagnostics import benchmark_server
from anemoi.training.diagnostics.benchmark_server import MLFLOW_BENCHMARK_METRIC_PREFIX
from anemoi.training.diagnostics.benchmark_server import MLFLOW_COMMIT_TAG
from anemoi.training.diagnostics.benchmark_server import MLFLOW_REFERENCE_TAG
from anemoi.training.diagnostics.benchmark_server import MLFLOW_TEST_CASE_TAG
from anemoi.training.diagnostics.benchmark_server import REFERENCE_ENV_VAR
from anemoi.training.diagnostics.benchmark_server import BenchmarkValue
from anemoi.training.diagnostics.benchmark_server import _can_update_references
from anemoi.training.diagnostics.benchmark_server import _is_commit_in_project
from anemoi.training.diagnostics.benchmark_server import _reference_values_from_run
from anemoi.training.diagnostics.benchmark_server import compare_benchmark_values
from anemoi.training.diagnostics.benchmark_server import find_mlflow_reference_run
from anemoi.training.diagnostics.benchmark_server import log_benchmark_results_to_mlflow
from anemoi.training.diagnostics.benchmark_server import track_accuracy_final_loss

TODAY = date(2026, 12, 4)


def _run(run_id: str, commit: str, start_time: int, metrics: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, start_time=start_time, experiment_id="1"),
        data=SimpleNamespace(tags={MLFLOW_COMMIT_TAG: commit}, metrics=metrics or {}),
    )


class FakeClient:
    """Fake MLflow client. search_runs returns the runs in the order it receives them."""

    def __init__(self, runs: list | None = None, has_experiment: bool = True):
        self.runs = runs or []
        self.has_experiment = has_experiment
        self.search_kwargs = {}
        self.tags = {}
        self.metrics = {}

    def get_experiment_by_name(self, name: str) -> SimpleNamespace | None:
        return SimpleNamespace(experiment_id="1", name=name) if self.has_experiment else None

    def search_runs(self, **kwargs) -> list:
        self.search_kwargs = kwargs
        return self.runs

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        self.tags[(run_id, key)] = value

    def log_metric(self, run_id: str, key: str, value: float) -> None:
        self.metrics[(run_id, key)] = value


def test_find_reference_returns_newest_run_in_history(monkeypatch: pytest.MonkeyPatch) -> None:
    # The newest run has a commit which is not in the history of the branch, thus it is skipped.
    runs = [_run("new", "not-in-branch", 3), _run("mid", "in-branch", 2), _run("old", "in-branch-old", 1)]
    monkeypatch.setattr(benchmark_server, "_is_commit_in_project", lambda commit: commit.startswith("in-branch"))
    client = FakeClient(runs)

    run = find_mlflow_reference_run(client, "anemoi-core benchmark test", "lam")

    assert run.info.run_id == "mid"
    filter_string = client.search_kwargs["filter_string"]
    assert f"tags.`{MLFLOW_TEST_CASE_TAG}` = 'lam'" in filter_string
    assert f"tags.`{MLFLOW_REFERENCE_TAG}` = 'true'" in filter_string
    assert client.search_kwargs["order_by"] == ["attributes.start_time DESC"]


def test_find_reference_without_runs_returns_none() -> None:
    assert find_mlflow_reference_run(FakeClient([]), "anemoi-core benchmark test", "lam") is None
    assert find_mlflow_reference_run(FakeClient(has_experiment=False), "anemoi-core benchmark test", "lam") is None


def test_find_reference_without_shared_commit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_server, "_is_commit_in_project", lambda _commit: False)
    with pytest.raises(RuntimeError, match="merging 'main'"):
        find_mlflow_reference_run(FakeClient([_run("a", "abc", 1)]), "anemoi-core benchmark test", "lam")


def test_log_and_read_back_reference_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_server, "_current_branch", lambda: "main")
    local = [
        BenchmarkValue("avThroughputIterPerS", 2.0, "iter/s", TODAY, "abc", op=operator.ge, tolerance=10),
        BenchmarkValue("peakMemoryMB", 1000.0, "MB", TODAY, "abc", tolerance=1),
    ]
    client = FakeClient()

    log_benchmark_results_to_mlflow(client, "run", "lam", local)

    assert client.tags[("run", MLFLOW_COMMIT_TAG)] == "abc"
    assert client.tags[("run", MLFLOW_TEST_CASE_TAG)] == "lam"
    metrics = {key: value for (_, key), value in client.metrics.items()}
    assert metrics == {
        MLFLOW_BENCHMARK_METRIC_PREFIX + "avThroughputIterPerS": 2.0,
        MLFLOW_BENCHMARK_METRIC_PREFIX + "peakMemoryMB": 1000.0,
    }

    # Only the metrics present in the reference run give reference values.
    reference_run = _run("ref", "abc", 0, {MLFLOW_BENCHMARK_METRIC_PREFIX + "peakMemoryMB": 990.0})
    reference_values = _reference_values_from_run(reference_run, local)
    assert list(reference_values) == ["peakMemoryMB"]
    assert reference_values["peakMemoryMB"].value == 990.0
    assert reference_values["peakMemoryMB"].unit == "MB"


@pytest.mark.parametrize(
    ("local", "reference", "op", "tolerance", "passed"),
    [
        (2.0, 1.0, operator.ge, 10, True),  # throughput improved
        (0.95, 1.0, operator.ge, 10, True),  # throughput degraded, but in tolerance
        (0.8, 1.0, operator.ge, 10, False),  # throughput degraded
        (1000.0, 1005.0, operator.le, 1, True),  # memory improved
        (1005.0, 1000.0, operator.le, 1, True),  # memory degraded, but in tolerance
        (1100.0, 1000.0, operator.le, 1, False),  # memory degraded
    ],
)
def test_compare_benchmark_values(
    local: float,
    reference: float,
    op: object,
    tolerance: int,
    passed: bool,
) -> None:
    local_value = BenchmarkValue("x", local, "u", TODAY, "c", op=op, tolerance=tolerance)
    reference_value = BenchmarkValue("x", reference, "u", TODAY, "c")
    assert compare_benchmark_values(local_value, reference_value) is passed


def test_track_accuracy_final_loss_logs_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_server, "_current_branch", lambda: "my-branch")
    monkeypatch.setattr(benchmark_server, "get_git_revision_hash", lambda: "abc")
    client = FakeClient()

    track_accuracy_final_loss(client, "run", test_case="global", value=0.5)

    assert client.metrics == {("run", MLFLOW_BENCHMARK_METRIC_PREFIX + "accuracyFinalLoss"): 0.5}
    assert client.tags[("run", MLFLOW_COMMIT_TAG)] == "abc"
    assert client.tags[("run", MLFLOW_TEST_CASE_TAG)] == "global"
    # The accuracy run is never a reference for the performance benchmarks.
    assert ("run", MLFLOW_REFERENCE_TAG) not in client.tags


@pytest.mark.parametrize(
    ("env_value", "branch", "expected"),
    [
        ("1", "main", True),
        (None, "main", False),  # local run on a branch with the name main
        ("0", "main", False),
        ("1", "my-branch", False),
    ],
)
def test_can_update_references(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str | None,
    branch: str,
    expected: bool,
) -> None:
    if env_value is None:
        monkeypatch.delenv(REFERENCE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(REFERENCE_ENV_VAR, env_value)
    monkeypatch.setattr(benchmark_server, "_current_branch", lambda: branch)
    assert _can_update_references() is expected


@pytest.mark.parametrize("commit", ["", "abc", "--output=/tmp/x", "HEAD", "A" * 40, "0" * 39, "0" * 41])
def test_is_commit_in_project_rejects_invalid_commits(commit: str) -> None:
    # The commit tags come from the MLflow server. Only full commit hashes go to git.
    assert _is_commit_in_project(commit) is False


def test_is_commit_in_project_accepts_head() -> None:
    head = benchmark_server.get_git_revision_hash()
    assert _is_commit_in_project(head) is True
