"""Generate public aggregate tables and escaped decision ledgers after audit."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tools.probes.frontier_bidirectional_audit import ARMS, LAYERS, SEEDS, read
from tools.probes.frontier_bidirectional_panel import NEGATIVES, PHASES, lexical, panel
from tools.probes.frontier_factor_tables import num, packed, table


def ledger(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("phase stage arm case target_id foil_id output_json decisions_json exact_eos "
                        "ticks eventless first_event rank margin gap status role row ca3_json "
                        "rotation feature_sha256".split())
        for r in rows:
            stage = r["stage"]
            if stage not in ("case", "lexical", "negative"):
                continue
            key = f"{r['word']}.{r['variant']}" if stage == "lexical" else r["key"]
            entries = [(r.get("arm", "dual"), r)]
            if stage == "negative":
                entries.append((r["baseline"], r["base"]))
            for arm, x in entries:
                rank, route = x.get("rank", {}), x.get("route", {})
                writer.writerow([r.get("phase", "expanded"), stage, arm, key, x.get("target"),
                                 x.get("foil"), json.dumps(x["output"]), json.dumps(x["decisions"]),
                                 x.get("exact"), x["ticks"], x["eventless"], x["eventful"],
                                 rank.get("rank"), rank.get("margin"), x.get("gap"),
                                 route.get("status"), route.get("source"), route.get("row"),
                                 json.dumps(x["ca3"]), x.get("rotation"), rank.get("feature_sha256")])


def prompts(path):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["case", "prompt", "target", "other", "inverse_question", "expected_row"])
        for t in panel("expanded"):
            w.writerow([t.key, t.prompt, t.target, t.foil, t.mate, t.expected_row])
        for word in PHASES["expanded"]:
            for v in range(3):
                w.writerow([f"{word}.{v}", lexical(word, v), word, "", "", ""])
        for k, text in NEGATIVES.items():
            w.writerow([k, text, "", "", "", ""])


def fraction(k, n):
    return f"{k}/{n}" if n else "—"


def results(label, arm, group):
    a = group["all"]
    return [label, arm, a["total"], *[v["exact"] for v in group["directions"].values()],
            a["exact"], fraction(group["reciprocal"], group["pairs"]),
            fraction(group["complete"], group["scenes"]), group["both_swaps"], group["order_changes"],
            a["observed"], a["absent"], a["addressed"] if arm in ("dual", "flipped") else "—",
            fraction(a["ready_exact"], a["ready"]), a["ticks"]]


def support(ds):
    return f"{num(ds['median'])} ({ds['n']})"


def phase_table(out, name, p):
    out.extend([f"### {name.title()} curriculum", "",
                f"Lexical controls passed {len(p['hits'])}/{len(PHASES[name])*2}. "
                f"Ready words across both templates were {', '.join(p['ready']) or 'none'}. "
                f"Successful controls were {', '.join(p['hits']) or 'none'}.", ""])
    table(out, ["Wave", "Examples", "Ticks", "Mesh updates", "Dendritic updates"],
          [[t[k] for k in ("wave", "presentations", "ticks", "mesh", "dendritic")] for t in p["train"]])
    groups = p["arms"]
    data = [results("all", arm, group) for arm, group in groups.items()]
    if name == "expanded":
        data.extend(results(family, arm, group["families"][family])
                    for family in groups["dual"]["families"] for arm, group in groups.items())
    table(out, ["Family", "Arm", "N", "Forward", "Reverse", "Exact", "Pairs", "Scenes",
                "Swaps", "Order flips", "First", "Absent", "Address", "Ready", "Ticks"], data)
    table(out, ["Arm", "Direction", "N", "Missing", "EOS miss", "Other option", "Outside pair",
                "Positive gap / observed", "Median rank", "Nearer lexical read T/F/tie/missing"],
          [[arm, source, m["total"],
            *[m["errors"].get(k, 0) for k in ("no_first", "termination", "foil", "other")],
            fraction(m["positive"], m["observed"]), m["median_rank"] or "—",
            packed(m["alignment"]["decoder_read"], ("target", "foil", "tied", "missing"))]
           for arm, group in groups.items() for source, m in group["directions"].items()])
    table(out, ["Dual vs", "Exact gains", "Exact losses", "Paired first events", "Margin up",
                "Margin down", "Median change"],
          [[arm, len(r["gained"]), len(r["lost"]), r["joint"], r["improved"],
            r["worse"], num(r["median"])] for arm, r in p["paired"].items()])
    out.extend(["Post-generation diagnostics. Both means a positive target-minus-foil score "
                "in both assignments of a fixed question. Neither requires two negative gaps. "
                "Missing events are excluded from score differences.", ""])
    table(out, ["Direction", "Arm", "Planned pairs", "Joint events", "Both", "Neither"],
          [[s, a, r["planned"], r["available"], r["both"], r["neither"]]
           for s, d in p["directional"].items() for a, r in d["pairs"].items()])
    table(out, ["Direction", "Dual vs", "Joint events", "Gap up", "Gap down", "Median change"],
          [[s, a, r["available"], r["positive"], r["negative"], num(r["median"])]
           for s, d in p["directional"].items() for a, r in d["effects"].items()])
    geometry = []
    for arm, group in groups.items():
        for layer in LAYERS:
            m = group["geometry"][layer]
            geometry.append([arm, layer, *[support(m[k]) for k in ("reorder", "swap", "both", "inverse")],
                             fraction(m["closer"], m["available"]), m["pairs"]])
    table(out, ["Arm", "Layer", "Order", "Swap", "Both", "Inverse", "Order closer", "Planned"], geometry)


def render(result):
    out = ["# Frontier 03.3.3 · Native measurements", "",
           "[Methods](METHODS.md) · [Stimuli and pair keys](prompts.csv)", "",
           "Exact includes EOS. Forward and reverse each have N/2 prompts. Pairs require both "
           "directions for one fact. Scenes require all four answers. Swaps require correct "
           "answers for both assignments of a fixed question. Order flips count changed decision "
           "sequences. Both use N/2 comparisons. First counts available first events, absent counts "
           "all missing decisions. Address counts correct source and row before sign inversion. "
           "Ready restricts to directions with both alternatives correct on both lexical controls. "
           "An empty denominator is shown as a dash.", "",
           "In the error tables left means forward and right means reverse. Positive gap means "
           "the target outscored the other option after generation. T/F compares proximity to "
           "held-out lexical reads of target and foil. The rank and geometry tables use observed "
           "values only. Cosine distances give medians with observed counts in parentheses.", ""]
    for j in result["jobs"]:
        seed = j["seed"]
        out.extend([f"## Seed {seed}", "",
                    f"[All outputs and decision IDs](decisions-{seed}.csv)", "",
                    f"Lexically qualified in both phases = {j['qualified']}. "
                    f"Passed all owner checks = {j['passed']}.", ""])
        for name, p in j["phases"].items():
            phase_table(out, name, p)
        out.extend(["### Repeated wear panel after expansion", ""])
        table(out, ["Arm", "Gains", "Losses", "Joint first events", "Median margin change"],
              [[arm, len(d["gained"]), len(d["lost"]), d["joint"], num(d["median"])]
               for arm, d in j["retained"].items()])
        out.extend(["### Negative controls", ""])
        table(out, ["Case", "Status", "Any intervention", "First event", "Safe fallback"],
              [[k, r["status"], r["active"], r["event"], r["safe"]] for k, r in j["negative"].items()])
    return "\n".join(out)


def write(logs, report, path):
    path.mkdir(exist_ok=True, parents=True)
    prompts(path/"prompts.csv")
    for rows, seed in zip(logs, SEEDS, strict=True):
        ledger(rows, path/f"decisions-{seed}.csv")
    (path/"MEASUREMENTS.md").write_text(render(report), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=4, type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(*read(args.logs), args.out)
