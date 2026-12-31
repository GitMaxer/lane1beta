"""Offline localization for witnessed speech. No source permissions, writer or native imports."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from tools.probes.frontier_continuation_audit import EOS, audit, decisions, require, study, transfer
from tools.probes.frontier_continuation_tables import load_ledger
from tools.probes.frontier_factor_tables import table


def unavoidable_errors(observations):
    """Fixed-decoder bound within ONE owner and readout. Restrict to actual second events."""
    groups = defaultdict(Counter)
    winners = {}
    for feature, expected, winner in observations:
        require(winners.setdefault(feature, winner) == winner, "one read feature had two winners")
        groups[feature][expected] += 1
    return sum(sum(freq.values())-max(freq.values()) for freq in groups.values())


def second(row):
    return len(row["steps"]) >= 2 and row["steps"][1]["event"]


def prompt_pairs(group):
    """Ordinary vs double. Their first answers must both match, but prompts may differ."""
    observations = []
    counts = Counter()
    for key, double in group.items():
        if double["task"] != "two":
            continue
        single = group[key[4:]]
        counts["requests"] += 1
        if not all(r["ids"][:1] == r["expected"][:1] and second(r) for r in (single, double)):
            continue
        require(single["ids"][0] == double["ids"][0], "inconsistent matched prefix")
        counts["matched"] += 1
        a, b = single["steps"][1], double["steps"][1]
        counts["same_input"] += single["path"][1]["delivered"] == double["path"][1]["delivered"]
        counts["same_feature"] += a["feature"] == b["feature"]
        counts["same_winner"] += a["winner"] == b["winner"]
        counts["both_stop"] += a["winner"] == b["winner"] == EOS
        counts["correct_flip"] += a["winner"] == EOS and b["winner"] == double["expected"][1]
        counts["both_exact"] += single["exact"] and double["exact"]
        observations.append((a["feature"], EOS, a["winner"]))
        observations.append((b["feature"], double["expected"][1], b["winner"]))
    counts["bound_errors"] = unavoidable_errors(observations)
    return dict(counts)


def counterfactual(real, control):
    """Same prompt, same full first read. Compare the next decision conditional on a correct start."""
    counts, deltas = Counter(), []
    for key, b in control.items():
        a = real[key]
        require(a["prompt"] == b["prompt"] and a["steps"][0] == b["steps"][0]
                and a["path"][0] == b["path"][0], "unmatched counterfactual")
        wanted = a["expected"][:2]
        counts["requests"] += 1
        counts["gain"] += a["exact"] and not b["exact"]
        counts["loss"] += b["exact"] and not a["exact"]
        if a["ids"][:1] != wanted[:1]:
            continue
        counts["start"] += 1
        counts["prefix_gain"] += a["ids"][:2] == wanted and b["ids"][:2] != wanted
        counts["prefix_loss"] += b["ids"][:2] == wanted and a["ids"][:2] != wanted
        if not (second(a) and second(b)):
            continue
        counts["matched"] += 1
        counts["changed_input"] += a["path"][1]["delivered"] != b["path"][1]["delivered"]
        counts["changed_feature"] += a["steps"][1]["feature"] != b["steps"][1]["feature"]
        counts["changed_winner"] += a["ids"][1] != b["ids"][1]
        da, db = (r["path"][1]["score"]["target_eos"] for r in (a, b))
        deltas.append(da-db)
    return dict(counts=counts, margin_changes=deltas)


def project(raw, job, panel):
    targets = {t.key: [job["labels"][w] for w in t.answer]+[EOS]
               for block, _, ts in panel.blocks() if block == "bound" for t in ts}
    groups = defaultdict(dict)
    for r in raw:
        if r["stage"] != "response" or r["block"] not in study.ARMS:
            continue
        # Labels live solely in this post-run audit. No control or writer consumes them.
        groups[r["block"]][r["key"]] = dict(r, expected=targets[r["key"]])
    result = dict(tag=job["tag"], owner=job["owner"], condition=job["condition"],
                  pairs={arm: prompt_pairs(groups[arm]) for arm in ("stock", "bound")},
                  controls={a: counterfactual(groups["bound"], groups[a]) for a in ("quiet", "roll")})
    return result


def collect(folder):
    result = {}
    for title, spec in (("primary", study), ("independent", transfer)):
        jobs, items = [], []
        for mode in spec.CONDITIONS:
            for seed in spec.SEEDS:
                raw = load_ledger(folder, f"{seed}-{mode}")
                job = audit(raw, spec is transfer)
                require(job["tag"] == f"{seed}-{mode}", "wrong file")
                jobs.append(job)
                items.append(project(raw, job, spec))
        decisions(jobs, spec is transfer)
        result[title] = items
    return result


def render(panels):
    out = ["# Second-decision localization", "",
           "Matched starts require the expected first ID in both runs and two real second events. "
           "Pairs compare different ordinary and double prompts. Same input concerns the phase query "
           "before the contextual mixture. Same feature concerns the full physical decoder input hash. "
           "Correct flip means stop on single and emit the requested word on double. Both exact also "
           "requires subsequent EOS. The last column lower-bounds unavoidable mistakes for any "
           "deterministic decoder of the observed features alone, grouped within each fixed owner. "
           "Missing events are excluded here and retained in the source accuracy denominators.", ""]
    first, second_rows = [], []
    for title, jobs in panels.items():
        for mode in dict.fromkeys(j["condition"] for j in jobs):
            group = [j for j in jobs if j["condition"] == mode]
            for arm in ("stock", "bound"):
                v = sum((Counter(j["pairs"][arm]) for j in group), Counter())
                first.append([title, mode, arm, *[v[k] for k in (
                    "requests", "matched", "same_input", "same_feature", "same_winner", "both_stop",
                    "correct_flip", "both_exact", "bound_errors")]])
            for control in ("quiet", "roll"):
                c = [j["controls"][control] for j in group]
                v = sum((Counter(r["counts"]) for r in c), Counter())
                changes = [d for r in c for d in r["margin_changes"]]
                second_rows.append([title, mode, control, *[v[k] for k in (
                    "requests", "start", "matched", "changed_input", "changed_feature", "changed_winner",
                    "prefix_gain", "prefix_loss", "gain", "loss")],
                    f"{median(changes):.4f}" if changes else "—"])
    table(out, ["Panel", "Mode", "Arm", "N", "Matched", "Same input", "Same feature", "Same winner",
                "Both EOS", "Correct flip", "Both exact", "Min errors"], first)
    out.extend(["## Change only the second query", "",
                "Each double prompt and first physical read are identical within the pair. Compare bound "
                "against a neutral query or a one-coordinate rotation. Prefix gains and losses require "
                "the first two IDs. Full gains and losses include final EOS. Counts retain missing events "
                "as failures. Hash and margin comparisons require two second events. Delta is the median "
                "paired difference in target minus EOS score, bound less control.", ""])
    table(out, ["Panel", "Mode", "Control", "N", "Start", "Matched", "Input Δ", "Feature Δ", "Winner Δ",
                "Prefix +", "Prefix −", "Full +", "Full −", "Delta"], second_rows)
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipts", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = collect(args.receipts)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"CONTRASTS.md").write_text(render(data), encoding="utf-8")
    (args.out/"contrasts.json").write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")
