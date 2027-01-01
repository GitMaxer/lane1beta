"""Descriptive single-process CPU time of induction, including window setup."""

import json
from statistics import median
from time import process_time_ns

from .automaton import induce
from .experiment import learn
from .sandbox import CONTROLS, Stream


def benchmark():
    samples = []
    for seed in range(7401, 7413):
        stream = Stream(seed, "four")
        model = learn(stream, *stream.calibrate())
        samples.append((model.trace, len(model.bank)))
    result = {"basic": [], "indexed": []}
    for repeat in range(6):
        for h in (0, 6) if repeat % 2 == 0 else (6, 0):
            start = process_time_ns()
            for trace, effects in samples:
                induce(trace, CONTROLS, effects, horizon=h)
            elapsed = process_time_ns() - start
            if repeat:
                result["basic" if not h else "indexed"].append(elapsed / 1e6)
    return {
        name: {"runs_ms": times, "median_ms": median(times)}
        for name, times in result.items()
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
