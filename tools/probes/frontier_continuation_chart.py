"""Generate a per-request map of assisted doubles from verified Frontier 03.3.6 receipts."""
import argparse
import json
from html import escape
from pathlib import Path

from tools.probes.frontier_continuation_audit import PROBES, study, transfer

PALETTE = {
    "exact": ("+", "Exact with EOS", "#67e4bf"),
    "immediate": ("0", "Immediate EOS", "#e7a5fe"),
    "wrong_first": ("×", "Wrong first", "#f595a1"),
    "early": ("S", "EOS after one", "#ffc268"),
    "wrong_second": ("2", "Wrong second", "#ff8365"),
    "extra_word": ("3", "Extra word", "#88baff"),
    "absent": ("M", "Missing event", "#becbdb"),
}
ROLES = ("Person", "Color", "Object")


def render(data):
    width, height = 1260, 1296
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif">',
             '<title>Native continuation by training condition and query</title>',
             '<rect width="100%" height="100%" fill="#0c1726"/>']

    def label(x, y, value, size=16, color="#e8f4ff", bold=False, align="start"):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    def tile(x, y, key, hint):
        symbol, _, color = PALETTE[key]
        lines.append(f'<g><title>{escape(hint)}</title><rect x="{x}" y="{y}" rx="5" width="27" '
                     f'height="25" fill="{color}"/>')
        label(x+13.5, y+18, symbol, 16, "#112135", True, "middle")
        lines.append("</g>")

    label(32, 38, "ZIWAGO  /  FRONTIER 03.3.6", 16, "#67e4bf", True)
    label(32, 86, "Where does the two-word answer end?", 34, bold=True)
    label(32, 120, "Each cell shows one free response. The speaker must emit both words and then stop.",
          19, "#bfd1e5")
    for x, (key, (_, title, _)) in zip((32, 210, 389, 540, 714, 894, 1047), PALETTE.items(), strict=True):
        tile(x, 146, key, title)
        label(x+35, 164, title, 15)
    keys = [k for k, t in PROBES.items() if t.task == "two"]
    keys.sort(key=lambda k: (k[4], int(PROBES[k].source), k))
    require_n = 18
    if len(keys) != require_n:
        raise ValueError("unexpected panel width")

    def x_at(i):
        return 234+32*i+10*(i//3)+14*(i//9)

    def center(i):
        return x_at(i)+45

    y = 204
    for part, spec, title in (("primary", study, "Original vocabulary"),
                              ("replication", transfer, "Independent vocabulary")):
        label(32, y+14, title, 19, "#67e4bf", True)
        for i, scene in enumerate(("NORTH", "SOUTH")):
            label(center(i*9+3), y+14, scene, 15, "#a9c5e1", True, "middle")
        for i in range(6):
            label(center(i*3), y+42, ROLES[i%3], 15, align="middle")
        label(32, y+42, "Training", 15)
        label(164, y+42, "Seed", 15)
        for i, col in enumerate(("Single", "Silent", "First", "Prefix", "Exact")):
            label(908+i*74, y+42, col, 15, "#bfd1e5", True, "middle")
        y += 59
        by_seed = {(j["condition"], j["seed"]): j for j in data[part]["jobs"]}
        for mode in spec.CONDITIONS:
            lines.append(f'<rect x="18" y="{y-6}" rx="10" width="1224" height="111" fill="#16293e"/>')
            for n, seed in enumerate(spec.SEEDS):
                j = by_seed[mode, seed]
                d, a = j["doubles"]["bound"], j["answers"]["bound"]
                if n == 1:
                    label(32, y+18, mode.title(), 17, "#e8f4ff", True)
                label(164, y+18, seed, 16, "#bfd1e5")
                for i, key in enumerate(keys):
                    status = d["outcomes"][key]
                    t = PROBES[key] if part == "primary" else transfer.convert(PROBES[key])
                    tile(x_at(i), y, "absent" if status.startswith("missing") else status,
                         f"{seed} {mode} · {t.prompt} · {status}")
                for i, value in enumerate((len(a["ordinary"]), len(a["silent"]), d["first"],
                                           d["prefix"], d["exact"])):
                    label(908+i*74, y+18, value, 17, "#67e4bf" if i == 4 else "#f2f7ff",
                          i == 4, "middle")
                y += 36
            y += 14
        y += 20
    label(32, y+7, "Roles identify the cue to repeat. Each group has three rows from one scene. Counts are out of 18.",
          16, "#bfd1e5")
    label(32, y+36, "Single and Silent are separate instructions. First and Prefix require one or two correct IDs. Exact also requires EOS.",
          16, "#bfd1e5")
    lines.append("</svg>")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    result = json.loads((folder/"audit.json").read_text(encoding="utf-8"))
    (folder/"continuation.svg").write_text(render(result), encoding="utf-8")
