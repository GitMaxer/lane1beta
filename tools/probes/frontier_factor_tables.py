"""Reproduce the 03.3.2 decision ledgers and tables from four native logs."""
from __future__ import annotations

import argparse
import csv
import json
import itertools
from pathlib import Path

from tools.probes.frontier_factor_audit import audit, combine, parse
from tools.probes.frontier_factor_panel import ARMS, EDGES, FAMILIES, SEEDS, SLOTS, LAYERS


def ledger(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("stage phase arm case target_id output_json decisions_json exact_eos "
                        "ticks eventless first_event rank margin selected_row route poles "
                        "residual event_budget delivered ca3_json".split())
        for r in rows:
            if r["stage"] not in ("A", "case"):
                continue
            rank, info = r.get("rank", {}), r.get("route", {})
            target = r.get("target")
            if target is None:
                target = next(x["mapping"] for x in rows if x["stage"] == "labels")[r["key"].split("-")[-1]]
            writer.writerow([r["stage"], r.get("phase", "post"), r["arm"], r["key"], target,
                             json.dumps(r["output"]), json.dumps(r["decisions"]), r["exact"],
                             r["ticks"], r["eventless"], r.get("eventful"), rank.get("rank"),
                             rank.get("margin"), info.get("selected_row"), info.get("status"),
                             r.get("poles"), r.get("residual"), info.get("budget"),
                             info.get("delivered"), json.dumps(r["ca3"]) if "ca3" in r else ""])


def order_ledger(logs, path):
    """Descriptive follow-up only. Preserve reordering pairs, including failures."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("seed arm family focus ca3_change base_ca3_json para_ca3_json "
                        "decision_change both_exact identity value prepared_query decoder_query "
                        "presented_mesh_input l5 decoder_read".split())
        for seed, rows in zip(SEEDS, logs, strict=True):
            cases = {(r["arm"], r["key"]): r for r in rows if r["stage"] == "case"}
            geo = {(r["arm"], r["group"]): r["layers"] for r in rows if r["stage"] == "geometry"}
            for arm, group, i in itertools.product(("bound", "factor"), FAMILIES[:6], (0, 1)):
                a, b = [cases[arm, f"{group}.{v}.{i}"] for v in ("base", "para")]
                if a["ca3"] == b["ca3"]:
                    change = "identical"
                elif sorted(a["ca3"]) == sorted(b["ca3"]):
                    change = "order"
                else:
                    change = "membership"
                distances = {k: v[EDGES.index((i, i+4))] for k, v in geo[arm, group].items()}
                writer.writerow([seed, arm, group, i, change, json.dumps(a["ca3"]), json.dumps(b["ca3"]),
                                 a["decisions"] != b["decisions"], a["exact"] and b["exact"],
                                 distances.get("identity"), distances.get("value"),
                                 *[distances[k] for k in LAYERS[1:]]])


def table(out, columns, rows):
    out.append("| " + " | ".join(columns) + " |")
    out.append("|" + "---|" * len(columns))
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("table width")
        out.append("| " + " | ".join(map(str, row)) + " |")
    out.append("")


def num(n):
    return "—" if n is None else f"{n:.5f}"


def axis_cell(r):
    return f"{num(r['median'])} ({r['observed']}/{r['total']})"


def packed(record, keys):
    return "/".join(str(record.get(name, 0)) for name in keys)


def breakdown(out, j):
    a, seed = j["controls"], j["seed"]
    out.extend([f"## Seed {seed}", "",
                f"[All outputs and decision IDs](decisions-{seed}.csv)", "",
                f"Lexical controls out of eight. Fresh {a['freshstock']}, "
                f"post-training {a['poststock']}, factor inactive {a['postfactor']}. "
                f"A qualified = {a['qualified']}. All checks passed = {j['passed']}.", ""])
    table(out, ["A wave", "Examples", "Ticks", "Mesh updates", "Dendritic updates"],
          [[t[k] for k in ("wave", "presentations", "ticks", "mesh", "dendritic")] for t in j["train"]])
    out.extend(["### Free answers", "",
                "Exact includes EOS. Events, absent decisions, correct key rows and ticks refer to "
                "the 36 primary prompts. Stock bypasses routing. Query logs addresses without using "
                "them. The two stress columns count familiar and red targets in the same 12 prompts.", ""])
    table(out, ["Arm", "Original /24", "Transfer /12", "Primary /36", "Familiar /6", "Red /6",
                "First events /36", "Absent decisions", "Correct key /36", "Ticks"],
          [[arm, *[r[s]["exact"] for s in ("original", "transfer", "primary", "familiar", "red")],
            r["primary"]["events"], r["primary"]["no_event"],
            r["primary"]["correct_key"] if arm != "stock" else "—", r["primary"]["ticks"]]
           for arm, r in j["arms"].items()])
    out.extend(["All family counts below are exact out of six.", ""])
    table(out, ["Family", *ARMS],
          [[f, *[r["primary" if i < 6 else "stress"]["family"].get(f, 0)
                 for r in j["arms"].values()]] for i, f in enumerate(FAMILIES)])
    out.extend(["### Paired primary differences", "",
                "Factor compared to each control. Margin changes use only prompts where both "
                "first decisions had a physical event. Decisions with missing events remain in "
                "the exact totals.", ""])
    delta = j["paired"]["primary"]
    table(out, ["Control", "Gains", "Losses", "Joint events /36", "Margin up", "Margin down", "Median change"],
          [[k, len(d["gained"]), len(d["lost"]), d["joint_events"], d["improved"],
            d["worse"], num(d["median_delta"])] for k, d in delta.items()])
    for k, d in delta.items():
        out.append(f"- Versus {k}. Gained {', '.join(d['gained']) or 'none'}. "
                   f"Lost {', '.join(d['lost']) or 'none'}.")
    out.extend(["", "### Geometry on six primary families", "",
                "Nearest base neighbor after exchange, counted as identity / attribute / tie / "
                "unavailable out of 12. Directional cosines show the median and available families "
                "out of six. Final columns are median cosine distances over observed pairs with "
                "support. Explicit slots are input controls. None of their lookups enter generation.", ""])
    entries, components = [], []
    bins = []
    for arm, geom in j["geometry"].items():
        for layer in LAYERS + (SLOTS if arm == "factor" else ()):
            z = geom[layer]["primary"]
            entries.append([arm, layer, packed(z["nearest"], ("identity", "attribute", "tie", "missing")),
                            *[axis_cell(z[key]) for key in ("identity_axis", "property_axis", "identity_change",
                                                           "property_change", "reorder")]])
            r = z["decomposition"]
            components.append([arm, layer, str(r["observed"])+"/"+str(r["total"]),
                               f"{r['energy']['total']:.5g}",
                               *[num(r["shares"][k]) for k in ("identity", "attribute", "interaction")],
                               axis_cell(r["abs_alignment"])])
            p = geom[layer]["parity"]
            bins.append([arm, layer, *[packed(p[v], ("aligned", "both_flipped", "wrong", "ambiguous",
                                                     "weak", "missing_code")) for v in ("base", "para", "swap")]])
    table(out, ["Arm", "Layer", "Nearest", "Identity axis", "Property axis",
                "Change entity", "Change property", "Reorder"], entries)
    out.extend(["### Factorial decomposition on primary prompts", "",
                "Sum of centered squared norms over complete families, then the fractions due "
                "to entity, property and interaction. Alignment is the median absolute cosine "
                "of the main effects over families with both axes defined. See methods for "
                "the scene-level confound in the interaction term.", ""])
    table(out, ["Arm", "Layer", "Families", "Energy", "Entity", "Property", "Interaction",
                "Alignment"], components)
    out.extend(["### Three-role diagnostic on the four original families", "",
                "Each cell reports aligned / both flipped / wrong / ambiguous / weak / missing "
                "out of 96 correlated lookups. The first two bins together are the 03.3.1 "
                "definition of correct completion. Only aligned requires both known references "
                "to be correct. The floor is 0.50 and the required gap exceeds 0.05.", ""])
    table(out, ["Arm", "Layer", "Base", "Order", "Swap"], bins)


def render(result):
    out = ["# Frontier 03.3.2 · Measured panels", "", "[Fixed design](README.md) · [Methods](METHODS.md)", "",
           "Generated from the four native receipts. Each seed has 240 free responses, 24 lexical "
           "controls and 10 repeat checks. Individual ledgers contain JSON-escaped free text and "
           "decision IDs. No rank or margin is imputed on an absent first event.", ""]
    for j in result["jobs"]:
        breakdown(out, j)
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=4, type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    logs = [parse(p.read_text(encoding="utf-8")) for p in args.logs]
    result = combine([audit(rows, seed) for rows, seed in zip(logs, SEEDS, strict=True)])
    args.out.mkdir(parents=True, exist_ok=True)
    for seed, rows in zip(SEEDS, logs, strict=True):
        ledger(rows, args.out/f"decisions-{seed}.csv")
    order_ledger(logs, args.out/"reorders.csv")
    (args.out/"MEASUREMENTS.md").write_text(render(result), encoding="utf-8")
