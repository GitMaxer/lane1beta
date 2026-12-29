"""Audit frozen model reproduction, exact outputs, silent stages and paired comparisons."""

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from tools.probes.amnl_flat import BUDGET, STAGES, load_codec, schedule
from tools.probes.amnl_panel import SEEDS, corpus, digest, heldout

ARMS = ("GPT2", "BPE", "bytes", "Unigram", "amnl")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def lexical(folder):
    receipt = json.loads((folder / "lexical.json").read_bytes())
    docs = dict(heldout(), train=corpus())
    rows = {}
    for arm in ARMS:
        model = load_codec(folder, arm)
        stats = receipt["arms"][arm]
        counts = {}
        for group, documents in docs.items():
            check(
                receipt["sets"][group]["sha"]
                == digest(json.dumps([d.hex() for d in documents]).encode()),
                "source drift",
            )
            streams = [model.encode(raw) for raw in documents]
            counts[group] = sum(map(len, streams))
            check(
                list(map(len, streams)) == stats["groups"][group]["tokens"],
                "route lengths",
            )
            check(
                all(
                    model.decode(ids) == raw
                    for ids, raw in zip(streams, documents, strict=True)
                ),
                "roundtrip",
            )
        elapsed = []
        for _ in range(11):
            start = time.perf_counter_ns()
            for group in ("README.md", "docs/ARCHITECTURE.md"):
                for raw in docs[group]:
                    model.encode(raw)
            elapsed.append((time.perf_counter_ns() - start) / 1.0e6)
        rows[arm] = {
            "tokens": counts,
            "median_ms_docs": statistics.median(elapsed),
            "synthetic": sum(
                v for k, v in counts.items() if k != "train" and "." not in k
            ),
            "repo": sum(v for k, v in counts.items() if "." in k),
            "budget_n": len(schedule(model)),
        }
    return rows


def geometry(folder):
    g = json.loads((folder / "geometry.json").read_bytes())
    rows = {}
    for name in (*ARMS, "anchors"):
        rows[name] = {}
        for channel in ("identity", "ordered", "dual"):
            ok = np.array([g[str(s)][name][channel] for s in SEEDS]) > 0
            rows[name][channel] = {
                "per_seed": ok.sum(1).tolist(),
                "n": int(ok.size),
                "hits": int(ok.sum()),
            }

    # 18 paired four-choice sets, keeping prompts and both seeds together.
    def means(name):
        return (
            (np.asarray([g[str(s)][name]["dual"] for s in SEEDS]) > 0)
            .reshape(len(SEEDS), -1, 8)
            .mean((0, 2))
        )

    delta = means("anchors") - means("amnl")
    boot = np.random.default_rng(2026).choice(delta, (10000, len(delta))).mean(1)
    rows["paired_fraction_gain"] = {
        "mean": float(delta.mean()),
        "cluster_percentile_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "clusters": len(delta),
    }
    return rows


def native(folder, name, mode):
    cases = []
    for seed in SEEDS:
        row = json.loads((folder / f"{name}-{seed}-{mode}.json").read_bytes())
        check(
            (row["arm"], row["seed"], row["mode"]) == (name, seed, mode),
            "identity mismatch",
        )
        check(
            row["same_text"]["source_bytes"] == 62
            and row["same_text"]["examples"] == 4,
            "text",
        )
        check(row["same_text"]["ticks"] + row["remaining"]["ticks"] == BUDGET, "clock")
        for group in ("after_text", "after_ticks", "transfer"):
            check(len(row[group]) == 4, "incomplete case set")
            for r in row[group]:
                check(
                    r["exact"]
                    == (
                        bytes.fromhex(r["raw_hex"]) == r["target"].encode()
                        and r["finish"] == "learned_eos"
                    ),
                    "incorrect exact metric",
                )
        cases.append(row)
    result = {
        "ticks": [r["same_text"]["ticks"] for r in cases],
        "budget_bytes": [
            r["same_text"]["source_bytes"] + r["remaining"]["source_bytes"]
            for r in cases
        ],
        "peak_MiB": [round(r["peak_rss_bytes"] / 2**20, 2) for r in cases],
        "same_text_s": [r["same_text"]["seconds"] for r in cases],
        "budget_s": [
            r["same_text"]["seconds"] + r["remaining"]["seconds"] for r in cases
        ],
        "eventless_train": [
            r["same_text"]["eventless"] + r["remaining"]["eventless"] for r in cases
        ],
        "blocked": [
            r["same_text"]["blocked"] + r["remaining"]["blocked"] for r in cases
        ],
    }
    for group in ("after_text", "after_ticks", "transfer"):
        outputs = [x for r in cases for x in r[group]]
        result[group] = {
            "correct": sum(x["exact"] for x in outputs),
            "total": len(outputs),
            "raw": dict(Counter(x["raw_hex"] for x in outputs)),
            "ticks": sum(x["ticks"] for x in outputs),
        }
    for stage in STAGES:
        pairs = [p[stage] for r in cases for p in r["contrasts"]["pairs"].values()]
        check(len(pairs) == 14, "contrast count")
        valid = [x for x in pairs if x is not None]
        result[stage] = {
            "total": len(pairs),
            "observed": len(valid),
            "missing": len(pairs) - len(valid),
            "exact": sum(x["exact"] for x in valid),
            "near": sum(x["near"] for x in valid),
        }
    return result


def audit(folder):
    report = {
        "lexical": lexical(folder),
        "geometry": geometry(folder),
        "native": {},
        "growth": {},
    }
    for arm, mode in [(n, "consistent") for n in ARMS] + [
        ("amnl", "native"),
        ("amnl", "anchors"),
    ]:
        result = native(folder, arm, mode)
        report["native"][arm + "_" + mode] = result
    for seed in SEEDS:
        row = json.loads((folder / f"growth-{seed}.json").read_bytes())
        check(row["before_state"] == row["restored_state"], "restore")
        check(
            row["new_training"]["ticks"] == row["control_training"]["ticks"],
            "growth ticks",
        )
        migration = json.loads((folder / f"migration-{seed}.json").read_bytes())
        check(
            migration["max_old_column_drift"] == 0 and migration["columns"] == 386,
            "retained projector",
        )
        check(
            migration["continued"]["ticks"] == row["control_training"]["ticks"],
            "migration ticks",
        )
        report["growth"][seed] = {
            "fixed_drift": migration["max_old_column_drift"],
            "same_old_answers": migration["same_old_answers"],
            "same_as_control": migration["same_as_control"],
            "migration_scores": {
                k: [x["exact"] for x in migration[k]]
                for k in (
                    "after_append",
                    "old_route",
                    "after_new",
                    "after_new_old_route",
                )
            },
            "admitted": row["gate"]["accepted"],
            "max_drift": row["max_old_column_drift"],
            "scores": {
                k: [x["exact"] for x in row[k]]
                for k in ("before", "forced", "after_new", "control", "new_recall")
            },
        }
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
