# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import csv
import json
import logging
import operator
import shutil
import tarfile
from collections.abc import Callable
from datetime import UTC
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any
from typing import Final
from urllib.parse import quote

from git import GitCommandError
from git import InvalidGitRepositoryError
from git import Repo
from omegaconf import DictConfig
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.cuda import memory_stats

LOGGER = logging.getLogger(__name__)

MLFLOW_LOG_RETENTION_LIMIT: Final = 60
# Run tag holding the last time (ms since epoch) a run was read as a comparison reference.
MLFLOW_LAST_USED_TAG: Final = "anemoi.last_used_as_reference"

# MLflow experiment which holds the runs of the performance benchmarks.
MLFLOW_BENCHMARK_EXPERIMENT: Final = "anemoi-benchmarks"
# Prefix of the metrics which hold the benchmark results of a run (e.g. "benchmark/peakMemoryMB").
MLFLOW_BENCHMARK_METRIC_PREFIX: Final = "benchmark/"
# Run tags which identify a benchmark run.
MLFLOW_COMMIT_TAG: Final = "anemoi.git.commit"
MLFLOW_BRANCH_TAG: Final = "anemoi.git.branch"
MLFLOW_TEST_CASE_TAG: Final = "anemoi.benchmark.test_case"
MLFLOW_PASSED_TAG: Final = "anemoi.benchmark.passed"
# Run tag set to "true" on runs that later runs can compare against: runs from main that passed.
MLFLOW_REFERENCE_TAG: Final = "anemoi.benchmark.reference"


class BenchmarkValue:
    """A class which stores information about a benchmark, and functions to output them."""

    def __init__(
        self,
        name: str,
        value: float,
        unit: str,
        date: str,
        commit: str,
        op: Callable[[Any, Any], bool] = operator.le,
        tolerance: int = 0,  # percentage
    ):
        self.name = name
        self.value = value
        self.unit = unit
        self.date = date
        self.commit = commit
        self.op = op
        self.tolerance = tolerance

    def __str__(self):
        return f"{self.name}: {self.value:.2f}{self.unit} (date: {self.date}, commit: {self.commit})"


def compare_benchmark_values(local_value: BenchmarkValue, reference_value: BenchmarkValue) -> bool:
    """Compare a local benchmark value with a reference value.

    Return True if the local value is better than the reference value, or if
    the difference is in the tolerance of the local value.
    """
    comp = local_value.op
    ref_val = reference_value.value
    local_val = local_value.value
    tolerance = local_value.tolerance

    # Sanity checking that benchmark metadata matches
    assert local_value.unit == reference_value.unit

    # Check if tests pass outright
    percent_diff = 1 - (ref_val / local_val)
    passed_within_tolerance = False
    if comp(percent_diff, 0):
        passed = True
    # didnt pass straight away, try pass within tolerance
    elif tolerance != 0 and tolerance / 100 >= abs(percent_diff):
        passed = True
        passed_within_tolerance = True
    else:
        passed = False

    result_str = ""
    if passed:
        if passed_within_tolerance:
            result_str += (
                f"PASS. Local value for {local_value.name} is within {tolerance}% tolerance of the reference value "
            )
        else:
            result_str += f"PASS. Local value for {local_value.name} has improved compared to the reference value "

    else:
        result_str += f"FAIL. Local value for {local_value.name} has degraded compared to the reference value "
    result_str += f"({local_val:.2f}{local_value.unit} local vs {ref_val:.2f}{reference_value.unit} reference)"
    LOGGER.info(result_str)

    return passed


def _make_tarfile(output_filename: str, source_dir: str) -> None:
    """Tars 'source_dir' to 'output_filename'."""
    with tarfile.open(output_filename, "w:gz") as tar:
        tar.add(source_dir, arcname=Path(source_dir).name)


def _tar_files(files: list[Path], tar_file: Path) -> None:
    """Takes a list of files and tars them, returns a path to the tar file."""
    tmp_dir = Path("./.tmp-tar-dir")
    tmp_dir.mkdir()
    for f in files:
        LOGGER.debug("Copying %s to %s...", f, tmp_dir)
        shutil.copy(f, tmp_dir)

    LOGGER.debug("Tar-ing files %s to %s", tmp_dir, tar_file)
    _make_tarfile(tar_file, tmp_dir)

    # clean up tmp_dir
    LOGGER.debug("Deleting %s", tmp_dir)
    shutil.rmtree(tmp_dir)


def _is_repo_on_branch(branch: str) -> bool:
    """Checks if a repo is on a given branch."""
    # find repo
    try:
        repo = Repo(".", search_parent_directories=True)
    except InvalidGitRepositoryError:
        LOGGER.debug("Not a git repository.")
        return False

    # find branch
    try:
        current_branch = repo.active_branch.name
    except TypeError:
        # Detached HEAD state, no active branch
        return False

    return branch == current_branch


# example output
#   isCommitInProject("34d9c6f4a3c7563d7a4a646e9d69544912932a13")=False
#   isCommitInProject("34d9c6f4a3c7563d7a4a646e9d69544912932a18")=True
#   cd .. # Not a git repository.
#   isCommitInProject("34d9c6f4a3c7563d7a4a646e9d69544912932a18")=False
def _is_commit_in_project(commit: str) -> bool:
    """Checks if a given commit is in the history of the repo this function was called inside.

    This function should be called from inside a git repo.
    It takes a given commit str and returns true if it is somewhere in the branches history
    This function is used when selecting which result to benchmark against,
    we will take the latest commit which is present in the branch
    This prevents tests failing because someone pushed a performance improvement and a developer hasnt merged
    """
    # find repo
    try:
        repo = Repo(".", search_parent_directories=True)
    except InvalidGitRepositoryError:
        LOGGER.debug("Not a git repository.")
        return False

    # find branch
    try:
        current_branch = repo.active_branch.name
    except TypeError:
        # Detached HEAD state, no active branch
        current_branch = None

    try:
        # Check if the commit is an ancestor of the current branch
        # if None -> In detached HEAD state, compare with HEAD
        branch_commit = repo.commit(current_branch) if current_branch is not None else repo.head.commit

        # Check if the given commit is reachable from the branch
        repo.git.merge_base("--is-ancestor", commit, branch_commit.hexsha)
    except GitCommandError:
        return False  # commit is not an ancestor or doesn't exist
    else:
        return True


def get_git_revision_hash() -> str:
    """Gets the commit of a given git repo."""
    try:
        repo = Repo(".", search_parent_directories=True)
    except InvalidGitRepositoryError as e:
        msg = "Not a Git repository"
        raise RuntimeError(msg) from e
    else:
        return repo.head.commit.hexsha


# this functon will find and open the profiler logs from the most recent benchmarking training run
# return_val = value for speed profiler or 'avg_time' for time_profiler
def open_log_file(profiler_path: str, filename: str) -> float:
    if filename == "time_profiler.csv":
        return_val = "avg_time"
        row_selector = "name"
        row_name = "run_training_batch"
    elif filename == "speed_profiler.csv":
        return_val = "value"
        row_selector = "metric"
        row_name = "training_avg_throughput"
    else:
        msg = f"Tried to open unknown log file: {filename}"
        raise ValueError(msg)

    # under /{profiler_path} there is a single random alphanumeric dir
    try:
        profiler_dir = next(iter(Path(profiler_path).glob("[a-z0-9]*/")))
    except IndexError as e:
        msg = f"Could not find a profiler dir under {profiler_path}."
        raise IndexError(msg) from e
    file_path = f"{profiler_dir}/{filename}"
    with Path(file_path).open(newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            if row.get(row_selector) == row_name:
                result = row.get(return_val)
                break
    return float(result)


def get_local_benchmark_results(profiler_path: str) -> list[BenchmarkValue]:
    """Function which runs after a profiler run.

    It parses the profiler logs and creates BenchmarkValue objects from them

    Returns [BenchmarkValue]
    If you want to add more benchmarks add them here
    """
    # read memory and mlflow stats
    stats = memory_stats(device=0)
    peak_active_mem_mb = stats["active_bytes.all.peak"] / 1024 / 1024
    av_training_throughput = open_log_file(profiler_path, "speed_profiler.csv")

    # get metadata
    commit = get_git_revision_hash()
    yyyy_mm_dd = datetime.now(tz=UTC).date()

    # create Benchmark value objects
    local_benchmark_results = []
    local_benchmark_results.append(
        BenchmarkValue(
            name="avThroughputIterPerS",
            value=av_training_throughput,
            unit="iter/s",
            date=yyyy_mm_dd,
            commit=commit,
            op=operator.ge,
            tolerance=10,
        ),
    )
    local_benchmark_results.append(
        BenchmarkValue(
            name="peakMemoryMB",
            value=peak_active_mem_mb,
            unit="MB",
            date=yyyy_mm_dd,
            commit=commit,
            tolerance=1,
        ),
    )  # added 1% tolerance here so it doesnt fail over a few stray kilobytes

    return local_benchmark_results


def get_local_benchmark_artifacts(profiler_path: str) -> list[Path]:
    """Runs after a benchmark and returns a list of paths to artifacts produced by the profiler.

    Currently it captures the pytorch trace file and the memory snapshot
    """
    profiler_path = Path(profiler_path)
    profiler_dir = next(iter(profiler_path.glob("[a-z0-9]*/")))

    # get memory snapshot
    memory_snapshot = Path(f"{profiler_dir}/memory_snapshot.pickle")
    if not memory_snapshot.exists():
        msg = f"Memory snapshot not found at: {memory_snapshot}"
        raise RuntimeError(msg)

    artifacts = [memory_snapshot]

    # get trace file
    # there can be multiple ${hostname}_${pid}\.None\.[0-9]+\.pt\.trace\.json files. 1 training + 1 valdation per device
    # but luckily if we take the first one thats always training on rank 0.
    trace_files = list(profiler_dir.glob("*.pt.trace.json"))
    if len(trace_files) == 0:
        LOGGER.info("Can't find a trace file under %s", profiler_dir)
    else:
        trace_file = Path(trace_files[0])
        if not trace_file.exists():
            msg = f"trace file not found at: {trace_file}"
            raise RuntimeError(msg)
        artifacts.append(trace_file)

    return artifacts


@rank_zero_only
def track_dataloader_benchmark_results(
    test_case: str,
    batches_per_second: float,
    tracking_uri: str,
    authentication: bool = True,
    experiment_name: str = MLFLOW_BENCHMARK_EXPERIMENT,
) -> None:
    """Log the dataloader throughput to a new MLflow run on main.

    The dataloader benchmark does not train, thus no MLflow run exists yet. This function
    creates a run, logs the throughput to it and tags it with the git commit.
    """
    if not _is_repo_on_branch("main"):
        LOGGER.info("Skipping dataloader benchmark tracking: not on main branch")
        return

    from anemoi.utils.mlflow.client import AnemoiMlflowClient

    client = AnemoiMlflowClient(tracking_uri, authentication=authentication)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment is not None else client.create_experiment(experiment_name)

    run_name = f"dataloader-{test_case}"
    run = client.create_run(experiment_id, run_name=run_name)
    value = BenchmarkValue(
        name="dataloaderThroughputIterPerS",
        value=batches_per_second,
        unit="iter/s",
        date=datetime.now(tz=UTC).date(),
        commit=get_git_revision_hash(),
        op=operator.ge,
        tolerance=10,
    )
    # No reference tag: no test compares with the dataloader runs, and the tag would let
    # find_mlflow_reference_run select this run as the reference of a training benchmark.
    log_benchmark_results_to_mlflow(client, run.info.run_id, test_case, [value])
    client.set_terminated(run.info.run_id)
    LOGGER.info("Logged dataloader benchmark results to MLflow run %s", run.info.run_id)

    prune_mlflow_runs(client=client, experiment_name=experiment_name, run_name=run_name)


@rank_zero_only
def track_accuracy_result(
    client: Any,
    run_id: str,
    test_case: str,
    value: float,
    *,
    name: str,
) -> None:
    """Log an accuracy result to the MLflow run of the accuracy test.

    The value is logged as the metric ``benchmark/<name>``. The run is tagged with its git
    commit, branch and test case, the same as the performance benchmarks, so that the results
    of main are easy to find and plot over time.
    """
    benchmark_value = BenchmarkValue(
        name=name,
        value=value,
        unit="",
        date=datetime.now(tz=UTC).date(),
        commit=get_git_revision_hash(),
    )
    LOGGER.info("Logging %s to MLflow run %s", benchmark_value, run_id)
    log_benchmark_results_to_mlflow(client, run_id, test_case, [benchmark_value])


track_accuracy_final_loss = partial(track_accuracy_result, name="accuracyFinalLoss")


def mark_mlflow_run_used(client: Any, run_id: str) -> None:
    """Records that ``run_id`` was just read as a reference, so pruning keeps it as recently used."""
    client.set_tag(run_id, MLFLOW_LAST_USED_TAG, str(int(datetime.now(tz=UTC).timestamp() * 1000)))


def _last_used(run: Any) -> int:
    """Most recent of the run's start time and the last time it was read as a reference."""
    return max(run.info.start_time, int(run.data.tags.get(MLFLOW_LAST_USED_TAG, 0)))


@rank_zero_only
def prune_mlflow_runs(
    client: Any,
    experiment_name: str,
    run_name: str,
    keep_latest: int = MLFLOW_LOG_RETENTION_LIMIT,
    protected_run_ids: list[str] | None = None,
) -> None:
    """Deletes old mlflow runs for a benchmark/accuracy test, keeping only the most recently used ones.

    Once such a test has passed, only its most recent mlflow runs are useful for future
    comparisons; older ones just accumulate on the tracking server. This keeps the
    ``keep_latest`` most recently used runs matching ``run_name`` within ``experiment_name``
    and deletes the rest. A run counts as used when it was written (its start time) or read
    as a reference (see ``mark_mlflow_run_used``), whichever is later, so a candidate
    reference that is being compared against survives other runs. Runs listed in
    ``protected_run_ids`` (e.g. the pinned reference) are always kept, regardless of age.

    client: an mlflow tracking client (e.g. AnemoiMlflowClient) exposing the standard
            MlflowClient interface (get_experiment_by_name, search_runs, delete_run).
    """
    if not _is_repo_on_branch("main"):
        LOGGER.info("Skipping mlflow run pruning: not on main branch")
        return

    protected_run_ids = set(protected_run_ids or [])
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        LOGGER.info("No mlflow experiment named '%s' found, nothing to prune", experiment_name)
        return

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
    )

    runs_to_maybe_delete = sorted(runs, key=_last_used, reverse=True)[keep_latest:]
    for run in runs_to_maybe_delete:
        if run.info.run_id in protected_run_ids:
            LOGGER.debug("Keeping protected mlflow run %s", run.info.run_id)
            continue
        LOGGER.info("Deleting mlflow run %s (exceeds retention limit of %s)", run.info.run_id, keep_latest)
        client.delete_run(run.info.run_id)


def _print_local_benchmark_results(local_benchmark_results: list[BenchmarkValue]) -> str:
    local_results_str = "Local benchmark results:\n"
    local_results_str += "-" * 20 + "\n"
    for benchmark_value in local_benchmark_results:
        local_results_str += str(benchmark_value) + "\n"
    local_results_str += "-" * 20 + "\n"
    return local_results_str


def _current_branch() -> str:
    """Return the name of the active git branch, or an empty string for a detached HEAD."""
    try:
        return Repo(".", search_parent_directories=True).active_branch.name
    except (InvalidGitRepositoryError, TypeError):
        return ""


def log_benchmark_results_to_mlflow(
    client: Any,
    run_id: str,
    test_case: str,
    benchmark_values: list[BenchmarkValue],
) -> None:
    """Log benchmark values as metrics of an MLflow run, and tag the run with its git commit.

    The tags let a later run find this run as a reference (see ``find_mlflow_reference_run``).
    """
    commit = benchmark_values[0].commit
    client.set_tag(run_id, MLFLOW_COMMIT_TAG, commit)
    client.set_tag(run_id, MLFLOW_BRANCH_TAG, _current_branch())
    client.set_tag(run_id, MLFLOW_TEST_CASE_TAG, test_case)
    for benchmark_value in benchmark_values:
        client.log_metric(run_id, MLFLOW_BENCHMARK_METRIC_PREFIX + benchmark_value.name, float(benchmark_value.value))


def find_mlflow_reference_run(client: Any, experiment_name: str, test_case: str) -> Any | None:
    """Find the reference run to compare a benchmark of ``test_case`` against.

    The reference is the most recent run which has the reference tag and whose commit is in
    the history of the current branch. Thus, a branch is not compared against improvements
    from main that it does not contain yet.

    Return None if the experiment has no reference runs for ``test_case``.
    Raise RuntimeError if reference runs exist, but none of their commits are in the history
    of the current branch.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(f"tags.`{MLFLOW_TEST_CASE_TAG}` = '{test_case}' and tags.`{MLFLOW_REFERENCE_TAG}` = 'true'"),
        order_by=["attributes.start_time DESC"],
    )
    if not runs:
        return None

    for run in runs:
        commit = run.data.tags.get(MLFLOW_COMMIT_TAG, "")
        if commit and _is_commit_in_project(commit):
            LOGGER.debug("Reference run %s has commit %s, which is in the project history", run.info.run_id, commit)
            return run
        LOGGER.debug("Commit '%s' of run %s is not in the project history", commit, run.info.run_id)

    msg = "Error. Couldn't find a reference run in MLflow sharing a commit with your branch.\n"
    msg += "Please consider merging 'main' to enable performance benchmarks"
    raise RuntimeError(msg)


def _reference_values_from_run(run: Any, local_values: list[BenchmarkValue]) -> dict[str, BenchmarkValue]:
    """Make reference BenchmarkValues from the metrics of an MLflow run."""
    commit = run.data.tags.get(MLFLOW_COMMIT_TAG, "")
    date = datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC).date()
    reference_values = {}
    for local_value in local_values:
        metric = MLFLOW_BENCHMARK_METRIC_PREFIX + local_value.name
        if metric not in run.data.metrics:
            LOGGER.info("Reference run %s has no metric '%s'", run.info.run_id, metric)
            continue
        reference_values[local_value.name] = BenchmarkValue(
            name=local_value.name,
            value=run.data.metrics[metric],
            unit=local_value.unit,
            date=date,
            commit=commit,
        )
    return reference_values


def _mlflow_compare_url(tracking_uri: str, experiment_id: str, *run_ids: str) -> str:
    """Return the URL of the MLflow UI page which compares the given runs."""
    runs = quote(json.dumps(list(run_ids)))
    experiments = quote(json.dumps([experiment_id]))
    return f"{tracking_uri.rstrip('/')}/#/compare-runs?runs={runs}&experiments={experiments}"


@rank_zero_only
def benchmark(
    cfg: DictConfig,
    test_case: str,
    run_id: str,
    update_data: bool = False,  # when this is true, the run is always made a reference
) -> None:
    """Compare the benchmark results of a run with a reference run in MLflow.

    The local results are logged to the MLflow run ``run_id``. The reference run is the most
    recent reference run for ``test_case`` with a commit in the history of the current branch.
    If all results pass and the branch is main (or ``update_data`` is True), the run becomes
    a reference for later runs, and old runs are pruned.
    """
    from anemoi.utils.mlflow.client import AnemoiMlflowClient

    mlflow_cfg = cfg.diagnostics.log.mlflow
    tracking_uri = mlflow_cfg.tracking_uri
    experiment_name = mlflow_cfg.experiment_name
    client = AnemoiMlflowClient(tracking_uri, authentication=mlflow_cfg.authentication)

    profiler_path = cfg.system.output.profiler
    local_benchmark_results = get_local_benchmark_results(profiler_path)
    log_benchmark_results_to_mlflow(client, run_id, test_case, local_benchmark_results)

    # Get reference benchmark results
    reference_run = find_mlflow_reference_run(client, experiment_name, test_case)
    if reference_run is None:
        LOGGER.info("No reference run for '%s' in MLflow experiment '%s'", test_case, experiment_name)
        reference_values = {}
    else:
        # Mark the reference as read, so pruning keeps it while it is still compared against.
        mark_mlflow_run_used(client, reference_run.info.run_id)
        reference_values = _reference_values_from_run(reference_run, local_benchmark_results)
        LOGGER.info(
            "Reference benchmark results (MLflow run %s):\n%s",
            reference_run.info.run_id,
            _print_local_benchmark_results(list(reference_values.values())),
        )
        LOGGER.info(
            "Compare the runs at: %s",
            _mlflow_compare_url(tracking_uri, reference_run.info.experiment_id, run_id, reference_run.info.run_id),
        )

    LOGGER.info(_print_local_benchmark_results(local_benchmark_results))

    # compare reference results against local results
    LOGGER.info("Comparing local benchmark results against reference values from MLflow")

    failed_tests = []
    for local_benchmark_value in local_benchmark_results:
        reference_value = reference_values.get(local_benchmark_value.name)
        if reference_value is None:
            LOGGER.info("%s has no reference value. Passing anyway", local_benchmark_value.name)
            continue
        if not compare_benchmark_values(local_benchmark_value, reference_value):
            failed_tests.append(local_benchmark_value.name)

    client.set_tag(run_id, MLFLOW_PASSED_TAG, str(not failed_tests).lower())

    if len(failed_tests) > 0:
        msg = f"The following tests failed: {failed_tests}"
        artifacts = get_local_benchmark_artifacts(profiler_path)
        artifacts_tar = Path(f"./{test_case}_artifacts.tar.gz")
        _tar_files(artifacts, artifacts_tar)
        LOGGER.info("Profiling artifacts from failed run stored under: %s", artifacts_tar)
        raise ValueError(msg)

    # the tests have passed, possibly make this run a reference for later runs
    update_data = update_data or _is_repo_on_branch("main")  # update if our branch is main
    if update_data:
        LOGGER.info("Marking MLflow run %s as a reference for '%s'", run_id, test_case)
        client.set_tag(run_id, MLFLOW_REFERENCE_TAG, "true")
        prune_mlflow_runs(client=client, experiment_name=experiment_name, run_name=mlflow_cfg.run_name)
