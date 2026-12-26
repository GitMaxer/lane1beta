"""Run trusted, importable experiment workers in separate spawn processes.

Workers must initialize identical inputs and return compact Checkpoint receipts.
This is process isolation, not a security sandbox or a reproducibility proof.
"""
import math
import multiprocessing as mp
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import pickle

from ziwago.organism.dual_path_validation import compare_trajectories


def _worker_entry(worker, output):
    # Trusted local worker only. Atomic publication after successful completion.
    result = list(worker())
    with open(output, "wb") as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _run_worker(worker, timeout, output):
    process = mp.get_context("spawn").Process(
        target=_worker_entry, args=(worker, str(output)))
    start = time.monotonic()
    process.start()
    try:
        process.join(timeout)
        if process.is_alive():
            raise TimeoutError("Experiment worker exceeded timeout")
        if process.exitcode != 0:
            raise RuntimeError(f"Experiment worker failed: exit {process.exitcode}")
        elapsed = time.monotonic() - start
        with output.open("rb") as stream:
            return pickle.load(stream), elapsed
    finally:
        if process.is_alive():
            process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
        process.close()


def run_isolated_experiment(reference_worker, candidate_worker, *, timeout=300.0):
    """Run sequentially; timeout applies separately to each worker.

    Wall times include startup, initialization, capture and serialization.
    They are not isolated neural kernel timings. Workers must be picklable
    top-level callables and must not launch unmanaged descendant processes.
    """
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    with TemporaryDirectory(prefix="ziwago_experiment_") as directory:
        root = Path(directory)
        reference, rt = _run_worker(reference_worker, timeout, root / "reference.pkl")
        candidate, ct = _run_worker(candidate_worker, timeout, root / "candidate.pkl")
        report = compare_trajectories(reference, candidate)
    report.update(reference_wall_seconds=rt, candidate_wall_seconds=ct,
                  timing_scope="process_startup_through_exit",
                  isolation="sequential_spawn")
    return report
