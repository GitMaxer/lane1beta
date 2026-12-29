"""Generate 03.3.5 measurements, exact output ledgers and aggregate receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from tools.probes.frontier_binding_audit import (
    SHORT, WORDS, contrast, episode, identifier, layout, lex, read)
from tools.probes.frontier_factor_tables import table
from tools.probes.frontier_initiation_tables import ledger


def link(j):
    return f"[{j['tag']}](decisions-{j['tag']}.csv)"


def render(result):
    out = ["# Frontier 03.3.5 · Measurements", "",
           "[Lexical protocol](README.md) · [Episode protocol](EPISODE.md) · [Receipts](audit.json)", "",
           "Exact includes EOS. Every linked instance contains all decisions in CSV form. "
           "Primary and context studies have different training methods and denominators. "
           "None of the repeated checks enter accuracy counts.", "", "## Fixed decisions", ""]
    decision = result["decisions"]
    rows = [(k, "passed" if v else "unmet")
            for k, v in (("Lexical separation", decision["separation"]),
                         ("Transport on native", decision["transfer"]["native"]),
                         ("Transport on contrast", decision["transfer"]["contrast"]),
                         ("Primary instruction triples", decision["lexical_instructions"]),
                         ("Context dependence", decision["context"]),
                         ("Two-phase instructions", decision["phase"]))]
    table(out, ["Check", "Result"], rows)
    primary = [j for j in result["jobs"] if j["study"] == "lexical"]
    secondary = [j for j in result["jobs"] if j["study"] == "episode"]
    out.extend(["## Vocabulary and CA3", "",
                "Raw removes the sensory hook at evaluation. Before uses the training condition. "
                "Short counts red and bag on both prompts. The last two columns give a common CA3 "
                "index only if both prompts agree on a single nonnegative index. "
                "Distinct counts unique consistent poles out of nine words.", ""])
    table(out, ["Instance", "Raw /18", "Before /18", "Seen /9", "Withheld /9", "Short /4",
                "Distinct", "Red", "Bag", "CA3 size", "Prepared rank"],
          [[link(j), j["raw"]["exact"], *[j["before"][k] for k in ("exact", "seen", "held", "short", "distinct")],
            *j["before"]["red_bag"], j["poles"], j["fit"]["prepared_rank"]] for j in primary])
    pairs = []
    for seed in lex.SEEDS:
        a, b = [next(j for j in primary if j["seed"] == seed and j["cohort"] == c) for c in lex.COHORTS]
        changes = contrast(b["before"], a["before"])
        pairs.append([seed, b["before"]["short"]-a["before"]["short"],
                      b["before"]["exact"]-a["before"]["exact"]-b["before"]["short"]+a["before"]["short"],
                      ", ".join(changes["gain"]) or "—", ", ".join(changes["loss"]) or "—"])
    table(out, ["Seed", "Short change", "Other change", "New lexical hits", "Lost lexical hits"], pairs)
    out.extend(["## Three-role questions", "",
                "Each instance contributes 36 ordinary questions, 18 reciprocal pairs, 18 same-cue "
                "pairs across assignments and 18 same-cue pairs across requests. Second is the subset "
                "of immediate stops where the intended token was uniquely second. Missing includes "
                "any absent decision. Folds counts audited omissions. Poles counts accepted bank reads. "
                "Stock has no external address. Other inapplicable counts are also zero.", ""])
    fields = ("exact", "pairs", "assignments", "requests", "stopped", "second", "absent",
              "addressed", "folds", "bank_reads")
    columns = ["Arm", "Exact", "Pairs", "Assignments", "Requests", "EOS", "Second", "Missing",
               "Address", "Folds", "Poles"]
    for c in lex.COHORTS:
        group = [j for j in primary if j["cohort"] == c]
        out.extend([f"### {c.title()} · 144 questions per arm", ""])
        table(out, columns, [[a, *[sum(j["arms"][a][f] for j in group) for f in fields]] for a in lex.ARMS])
        table(out, ["Arm"]+[w+" /16" for w in WORDS],
              [[a, *[sum(j["words"][a].get(w, 0) for j in group) for w in WORDS]] for a in lex.ARMS])
        out.extend(["Match the same request on the same instance. Rescue counts direct immediate "
                    "stops followed by exact transport. New stop counts any direct response other than "
                    "an immediate stop that becomes an immediate stop. Red and bag have eight queries "
                    "per instance combined.", ""])
        table(out, ["Instance"]+list(lex.ARMS)+["Gained", "Lost", "Rescue", "New stop", "Short transport"],
              [[link(j), *[j["arms"][a]["exact"] for a in lex.ARMS],
                len(j["vs_direct"]["gain"]), len(j["vs_direct"]["loss"]),
                j["rescues"], j["new_stops"], sum(j["words"]["transport"].get(w, 0) for w in SHORT)]
               for j in group])
        table(out, ["Instance"]+[a+" pairs" for a in lex.ARMS],
              [[link(j)]+[j["arms"][a]["pairs"] for a in lex.ARMS] for j in group])
    out.extend(["## Alignment and controls", "",
                "Median across the nine target identities. These are geometric comparisons at "
                "the isolated inputs. Only the full condition has correctly paired in-sample "
                "targets. Both omit and transport withhold the activation being compared. "
                "Training reads include all CA3 attempts, potentially several per utterance.", ""])
    table(out, ["Instance", "Training reads", "Adjusted", "Before adjusted", "Gain", "Full",
                "Shuffle", "Omit", "Transport"],
          [[link(j), *[sum(w["sensory"][f] for w in j["training"]) for f in ("reads", "changed")],
            j["blocks"]["before"]["sensory"]["changed"],
            f"{median(j['fit']['gains']):.4f}",
            *[f"{median(j['fit']['cosines'][a]):.4f}" for a in ("full", "shuffle", "omit", "transport")]]
           for j in primary])
    cf = ("joint_address", "joint", "safe", "ordinary", "silent", "two", "identical", "triples")
    table(out, ["Cohort", "Arm", "Joint address", "Joint exact", "Fallback", "Ordinary", "Silence",
                "Two", "Identical", "Triple"],
          [[c, a, *[sum(j["controls"][a][k] for j in primary if j["cohort"] == c) for k in cf]]
           for c in lex.COHORTS for a in lex.CONTROL])
    out.extend(["All control columns above are out of 12. Identical counts triples with the same "
                "IDs on all requests. Triple requires all three exact. Fallback requires abstention "
                "and stock parity. Full per-instance measurements are in audit.json.", "",
                "## Separate contextual study", "",
                "Both raw and assisted imitation use the taught phrases. Each column has nine "
                "opportunities. The memory was built from supplied observations outside the organism. "
                "Only the assisted arms have access to those observations.", ""])
    table(out, ["Instance", "Raw single", "Raw double", "Assisted single", "Assisted double",
                "Confirmed", "Pending", "Conflict"],
          [[link(j), *[j["echo"][b][k] for b in ("raw", "before") for k in ("one", "two")],
            *[j["snapshot"][f] for f in ("confirmed", "pending", "conflicts")]] for j in secondary])
    out.extend(["Ordinary questions only. Other context counts exact responses for the alternative "
                "context with cue and request held fixed. Rotate uses an 18-request subset with no "
                "reciprocal pairs. Matched bound is the bound score on the same subset as each arm.", ""])
    ef = ("n", "addressed", "exact", "pairs", "stopped", "absent", "redirected", "matched_bound")
    table(out, ["Instance", "Arm", "N", "Address", "Exact", "Pairs", "EOS", "Missing",
                "Other context", "Matched bound"],
          [[link(j), a, *[j["arms"][a][k] for k in ef]] for j in secondary for a in episode.ARMS])
    out.extend(["Each instance has 18 matched triples. Joint silence requires both an exact "
                "ordinary response and silence. Complete requires the correct two-word sequence "
                "as well. The last three columns count complete triples by source role, six each.", ""])
    tf = ("safe", "ordinary", "silent", "joint_silence", "two", "identical", "triples")
    table(out, ["Instance", "Arm", "Fallback /4", "Ordinary", "Silence", "Joint silence",
                "Two", "Identical", "Complete", "Person", "Color", "Object"],
          [[link(j), a, *[v[k] for k in tf], *v["by_source"]] for j in secondary for a, v in j["controls"].items()])
    out.extend(["## Native rollouts and teaching", "",
                "Each run includes controls and lexical rechecks. Extra windows are counted on all "
                "recorded responses. A learned stop can be immediate. Budget means the third "
                "decision was reached with no learned termination.", ""])
    table(out, ["Instance", "Recorded", "Learned stop", "Missing", "Budget", "Extra windows",
                "Presentations", "Training ticks", "Mesh updates", "Dendritic updates"],
          [[link(j), sum(j["finishes"].values()),
            *[j["finishes"].get(k, 0) for k in ("learned_eos", "no_mesh_event", "token_budget")],
            j["recovery"], *[sum(w[k] for w in j["training"]) for k in ("presentations", "ticks", "mesh", "dendritic")]]
           for j in result["jobs"]])
    return "\n".join(out)


def write(root, result, logs):
    root.mkdir(exist_ok=True, parents=True)
    jobs = {j["tag"]: j for j in result["jobs"]}
    for raw in logs:
        tag = identifier(raw[0])
        stimuli = [t for _, _, ts in layout(jobs[tag]["study"])[2] for t in ts]
        ledger(root/f"decisions-{tag}.csv", raw, jobs[tag], stimuli=stimuli)
    (root/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (root/"MEASUREMENTS.md").write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=11, type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(args.out, *read(args.logs))
