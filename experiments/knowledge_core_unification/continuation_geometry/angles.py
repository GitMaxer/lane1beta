"""Reconstruct focus angle from pre-codec cosine. No unmeasured decoder outcomes."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from tools.probes.frontier_continuation_audit import audit, phase, require, study, transfer
from tools.probes.frontier_continuation_tables import load_ledger
from tools.probes.frontier_factor_tables import table

FIXED = .125


def angles(cosine, after):
    require(math.isfinite(cosine) and abs(cosine) <= 1+1e-12, "invalid mixture cosine")
    c = min(1., max(-1., cosine))
    r = math.sqrt((1-c)*(1+c))
    require(r > 1e-6, "collinear input has no matched control")
    turn = math.atan2(4*r, 1+4*c)
    reached = c*math.cos(turn)+r*math.sin(turn)
    require(abs(reached-after) < 2e-6, "inconsistent focus receipt")
    return turn, c, after, c*math.cos(FIXED)+r*math.sin(FIXED), c*math.cos(FIXED)


def collect(folder):
    groups = defaultdict(list)
    for name, spec in (("primary", study), ("independent", transfer)):
        for mode in spec.CONDITIONS:
            if mode not in ("focus", "combined", "recovery"):
                continue
            for seed in spec.SEEDS:
                tag = f"{seed}-{mode}"
                raw = load_ledger(folder, tag)
                require(audit(raw, spec is transfer)["tag"] == tag, "mismatched owner")
                for row in raw:
                    if row["stage"] == "credit" and row["pos"] == 1:
                        stage, item = "teach "+phase(row), row
                    elif (row["stage"] == "response" and row["block"] == "bound"
                          and row["task"] in ("two", "relation") and len(row["path"]) >= 2):
                        stage, item = "read "+row["task"], row["path"][1]
                    else:
                        continue
                    require(item["focused"] and item["pos"] == 1, "wrong input")
                    groups[name, mode, stage].append(angles(item["before"], item["after"]))
    return groups


def render(groups):
    text = ["# Second-position turn angles", "",
            "All witnessed second mixtures in the indicated groups, including teaching calls with "
            "no Mesh event. Each row pools three owners. The angle in radians comes from the "
            "logged pre-rotation query cosine c and the known gain 4. Set r = sqrt(1 − c²). "
            "The turn is atan2(4r, 1 + 4c). The projected query cosine at any turn t is "
            "c cos(t) + r sin(t) when aligned and c cos(t) for an orthogonal tangent. "
            "The measured post-rotation cosine must agree within 0.000002.", "",
            "Before and after are recorded pre-codec cosines. The last two columns are calculated "
            "for a hypothetical 0.125 radian turn on the same initial mixture. They are geometry "
            "only. No fixed-angle or sham speech was run here. Each column reports a median "
            "except the marked minimum and maximum.", ""]
    rows = []
    for key, samples in sorted(groups.items()):
        turns, *cosines = zip(*samples)
        values = [min(turns), median(turns), max(turns), *(median(xs) for xs in cosines)]
        rows.append([*key, len(samples), *[f"{v:.4f}" for v in values]])
    table(text, ["Panel", "Mode", "Step", "N", "Min turn", "Turn", "Max turn", "Before", "After",
                 "Fixed aligned", "Fixed sham"], rows)
    return "\n".join(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipts", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.write_text(render(collect(args.receipts)), encoding="utf-8")
