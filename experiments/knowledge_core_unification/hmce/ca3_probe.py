"""Small CPU component probe. Two participants, identical types, opposite bindings."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import Code, Profile
from .geometry import unit

BASE = Path(__file__).resolve().parents[1]
SEEDS = (16103, 16111, 16127)
NOISE = (0.0, 0.25, 0.5)


def run(seed, pairs=8):
    from component_probe import digest, margin, noisy, observe, score
    from connectome import RelationalFiberConnectome

    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus

    rng = np.random.default_rng(seed)
    torch_rng = torch.get_rng_state().clone()
    base = Hippocampus(HippocampusCfg(), seed=seed)
    initial = digest(base)
    tags = Profile({"agent": 1, "patient": 1})
    rows = []
    for i in range(pairs):
        people = {n: unit(rng.normal(size=64)) for n in ("a", "b")}
        graph = RelationalFiberConnectome(people, ("agent", "patient"))
        common = unit(people["a"] + people["b"])
        codes = []
        zano = []
        for a, b in (("a", "b"), ("b", "a")):
            codes.append(Code(common, tags, {"agent": people[a], "patient": people[b]}))
            zano.append(unit(graph.bind("agent", a) + graph.bind("patient", b)))
        for mode, bank in (
            ("symmetric", [common, common]),
            ("role_sketch", zano),
            ("hmce", [c.compact() for c in codes]),
        ):
            vectors = [torch.tensor(v, dtype=torch.float32) for v in bank]
            h = copy.deepcopy(base)
            patterns = [observe(base, v)["pre"] for v in vectors]
            for p in patterns:
                h.reset_ca3_sequence()
                h.ca3_store(p)
            h.reset_ca3_sequence()
            bits = [h._binarize(p) > 0 for p in patterns]
            saved = digest(h)
            for j in range(2):
                for k, amount in enumerate(NOISE):
                    generator = torch.Generator().manual_seed(
                        seed * 1000 + i * 10 + j * 3 + k
                    )
                    q = noisy(vectors[j], generator, amount)
                    observed = observe(h, q)
                    sham = observe(h, q, True)
                    signals = {
                        "pre": observed["pre"],
                        "post": observed["post"],
                        "sham": sham["post"],
                    }
                    rows.append(
                        {
                            "pair": i,
                            "order": j,
                            "mode": mode,
                            "noise": amount,
                            "alias": torch.equal(*bits),
                            "energy": float(q @ q),
                            "steps": observed["steps"],
                            "sham_steps": sham["steps"],
                            "margins": {
                                key: margin(score(x, bits), j)
                                for key, x in signals.items()
                            },
                        }
                    )
            if digest(h) != saved:
                raise RuntimeError("CA3 retrieval mutated its owner")
    if digest(base) != initial or not torch.equal(torch_rng, torch.get_rng_state()):
        raise RuntimeError("component state drift")
    return {"seed": seed, "initial": initial, "rows": rows}


def evaluate():
    from ..global_merge.smoke import SHARED

    sys.path.extend(map(str, (*SHARED, BASE / "ca3")))
    import ziwago.memory.hippocampus as module

    runs = [run(seed) for seed in SEEDS]
    rows = [r for result in runs for r in result["rows"]]
    report = {}
    for mode in sorted({r["mode"] for r in rows}):
        arm = [r for r in rows if r["mode"] == mode]
        pairs = [r for r in arm if r["noise"] == 0 and r["order"] == 0]
        counts = {}
        for noise in NOISE:
            subset = [r for r in arm if r["noise"] == noise]
            counts[str(noise)] = {
                "n": len(subset),
                **{
                    stage: sum(r["margins"][stage] > 0 for r in subset)
                    for stage in ("pre", "post", "sham")
                },
            }
        report[mode] = {
            "pairs": len(pairs),
            "aliases": sum(r["alias"] for r in pairs),
            "strict": counts,
        }
    return {
        "scope": "synthetic role bindings, isolated CPU hippocampus",
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__)},
        "hippocampus_sha256": hashlib.sha256(
            Path(module.__file__).read_bytes()
        ).hexdigest(),
        "max_energy_error": max(abs(r["energy"] - 1) for r in rows),
        "summary": report,
        "runs": runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = evaluate()
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(result["summary"])
