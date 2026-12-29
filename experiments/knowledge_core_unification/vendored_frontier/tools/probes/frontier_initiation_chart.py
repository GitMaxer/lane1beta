"""Generate an accessible prompt-level comparison from the published CSVs."""
import argparse
import csv
import json
from html import escape
from pathlib import Path

from tools.probes.frontier_transfer import transfer

PALETTE = {"exact": ("+", "#6DE3BE"), "stop": ("S", "#FFC46B"),
           "absent": ("M", "#BDABFF"), "other": ("×", "#FF8B92")}


def outcome(row):
    if row["exact"] == "True":
        return "exact"
    if json.loads(row["ids_json"]) == [50256]:
        return "stop"
    if row["finish"] == "no_mesh_event":
        return "absent"
    return "other"


def render(root):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="938" viewBox="0 0 1240 938" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">Axis versus start on matched Ziwago prompts</title>',
           '<desc id="description">Each card shows two seeds on sixteen identical prompts. '
           'Results are grouped by target. Read the tables for exact counts.</desc>',
           '<rect width="1240" height="938" fill="#0B1422"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, words, size=16, color="#F6FAFF", bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(words))}</text>')

    def tile(x, y, kind, hint):
        glyph, color = PALETTE[kind]
        svg.append(f'<g><title>{escape(hint)}</title><rect x="{x}" y="{y}" width="20" '
                   f'height="24" rx="4" fill="{color}"/>')
        label(x+10, y+17, glyph, 14, "#101C2D", True, "middle")
        svg.append("</g>")

    label(32, 38, "ZIWAGO    /    FRONTIER 03.3.4", 15, "#6DE3BE", True)
    label(32, 83, "What changed on the first step?", 34, bold=True)
    label(32, 116, "Axis uses the signed contrast. Start adds the shared role component at 30° once.", 19)
    for x, kind, text in [(32, "exact", "Word and EOS"), (295, "stop", "Immediate EOS"),
                          (583, "absent", "Missing event"), (843, "other", "Other response")]:
        tile(x, 142, kind, text)
        label(x+30, 160, text)
    for i, family in enumerate(("Clothing", "Appearance", "Action", "Possession")):
        x, y = 30+(i % 2)*600, 191+(i//2)*331
        seed = 1889+i
        words, trials = transfer(seed)
        svg.append(f'<rect x="{x}" y="{y}" width="580" height="312" rx="16" fill="#152437"/>')
        label(x+21, y+37, family, 21, bold=True)
        label(x+553, y+36, "Exact", 15, "#AFC7DF", False, "end")
        for col, word in enumerate(words):
            label(x+157+col*100, y+75, word, 15, "#CEE1F6", True, "middle")
        for offset in range(2):
            s = seed+4*offset
            with (root/f"decisions-{s}.csv").open(encoding="utf-8") as file:
                rows = {(r["block"], r["key"]): r for r in csv.DictReader(file) if r["task"] == "relation"}
            top = y+90+offset*105
            label(x+21, top+11, f"Seed {s}", 14, "#AFC7DF")
            for n, arm in enumerate(("axis", "start")):
                h, count = top+21+33*n, 0
                label(x+21, h+18, arm.title(), 16, bold=n == 1)
                for col, word in enumerate(words):
                    for j, t in enumerate(t for t in trials if t.target == word):
                        r = rows[arm, t.key]
                        k = outcome(r)
                        count += k == "exact"
                        tile(x+112+col*100+j*23, h, k, f'{s} {arm} {t.key} {word} {k}')
                label(x+554, h+18, count, 17, bold=True, align="end")
    label(32, 879, "One square per question. Each target has two assignments × two clause orders.", 17)
    label(32, 910, "Each row covers 16 questions. All owners are shown, including failed lexical checks.",
          16, "#AFC7DF")
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    root = cli.parse_args().directory
    (root/"outcomes.svg").write_text(render(root), encoding="utf-8")
