import os
import time

import pytest

from ziwago.organism.dual_path_validation import Checkpoint
from ziwago.organism.isolated_experiment import run_isolated_experiment


def reference():
    assert os.environ.get("ZIWAGO_TEST_ISOLATION") is None
    os.environ["ZIWAGO_TEST_ISOLATION"] = "reference"
    return [Checkpoint(0, 1), Checkpoint(1, 2, 10)]


def candidate():
    assert os.environ.get("ZIWAGO_TEST_ISOLATION") is None
    return [Checkpoint(0, 1), Checkpoint(1, 2, 5)]


def failing():
    raise RuntimeError("intentional failure")


def slow():
    time.sleep(60)
    return []


def test_isolated_workers(monkeypatch):
    monkeypatch.delenv("ZIWAGO_TEST_ISOLATION", raising=False)
    report = run_isolated_experiment(reference, candidate, timeout=60)
    assert report["sampled_states_match"]
    assert report["work_reduction_fraction"] == .5
    assert report["reference_wall_seconds"] > 0
    assert not report["release_permitted"]
    assert "ZIWAGO_TEST_ISOLATION" not in os.environ


def test_worker_failure():
    with pytest.raises(RuntimeError, match="worker failed"):
        run_isolated_experiment(failing, candidate, timeout=60)


def test_worker_timeout():
    with pytest.raises(TimeoutError):
        run_isolated_experiment(slow, candidate, timeout=.1)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), True])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError):
        run_isolated_experiment(reference, candidate, timeout=timeout)
