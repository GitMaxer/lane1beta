"""Exploratory equal-information comparison of frozen readers under the same gate."""
from dataclasses import asdict
import json
from hkb import ContextReader
from .growth import treebanks, stats


def run():
    study = treebanks()
    out = {}
    for method in ("linear", "uniform", "adaptive"):
        reader = ContextReader(study.world, study.train, study.core, method=method)
        dest = {}
        for domain, (local, test) in study.destinations.items():
            gate = reader.validate(study.world, study.witness, local)
            base = reader.ablation(test, gate, "base")
            pred = reader.predict(test, gate)
            dest[domain] = dict(local=asdict(gate.local), allowed=gate.passed,
                                scores=stats(base, pred, study.truth[domain]))
        out[method] = dict(replication=asdict(gate.replication), destinations=dest,
                           correct=sum(d["scores"]["correct"] for d in dest.values()))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
