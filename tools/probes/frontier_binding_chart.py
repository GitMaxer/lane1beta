"""Generate an outcome map from the audited 03.3.5 CSVs."""
import argparse
import csv
from html import escape
from pathlib import Path

from tools.probes.frontier_binding_audit import WORDS, ep, lex, lp
from tools.probes.frontier_initiation_chart import PALETTE, outcome


def render(root):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1256" height="1260" viewBox="0 0 1256 1260" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">Speech transfer and instruction tests in Ziwago</title>',
           '<desc id="description">Top panels compare lexical teaching conditions. Each letter group '
           'has four questions for the same target. Bottom panels show the three instruction requests '
           'for each of eighteen linked cues, with a separate curriculum.</desc>',
           '<rect width="1256" height="1260" fill="#0C1726"/>', '<g font-family="DejaVu Sans, sans-serif">']
    ink, muted, teal, amber = "#F5FAFF", "#B6CDE5", "#6DE3BE", "#FFC46B"

    def label(x, y, msg, size=16, color=ink, bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(msg))}</text>')

    def tile(x, y, kind, hint):
        glyph, color = PALETTE[kind]
        svg.append(f'<g><title>{escape(hint)}</title><rect x="{x}" y="{y}" width="19" '
                   f'height="21" rx="4" fill="{color}"/>')
        label(x+9.5, y+15, glyph, 14, "#101C2D", True, "middle")
        svg.append("</g>")

    def load(tag):
        with (root/f"decisions-{tag}.csv").open(encoding="utf-8") as file:
            return {(r["block"], r["key"]): r for r in csv.DictReader(file)}

    def panel(x, y, w, h):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#16293D"/>')

    label(30, 37, "ZIWAGO     /     FRONTIER 03.3.5", 15, teal, True)
    label(30, 81, "Does the omitted word survive?", 34, bold=True)
    label(30, 113, "Each cell shows one free answer. Targets are grouped by word, with four requests per word.", 18, muted)
    for x, kind, msg in [(30, "exact", "Exact with EOS"), (309, "stop", "Immediate EOS"),
                         (576, "other", "Other response"), (874, "absent", "Missing event")]:
        tile(x, 134, kind, msg)
        label(x+28, 150, msg)
    labels = {"direct": "Direct", "omit": "Omit", "transport": "Transport"}
    trials = next(ts for b, _, ts in lp.blocks() if b == "direct")
    for col, w in enumerate(WORDS):
        label(290+101*col, 193, w, 17, amber if w in ("red", "bag") else ink, True, "middle")
    label(1206, 193, "Exact", 16, muted, align="end")
    for i, seed in enumerate(lex.SEEDS):
        y = 206+i*175
        panel(24, y, 1208, 166)
        for j, c in enumerate(lex.COHORTS):
            tag = f"{seed}-{c}"
            data = load(tag)
            top = y+8+j*80
            label(41, top+24, seed, 16, muted)
            label(41, top+49, c.title(), 16, teal if j else muted, True)
            for k, (a, name) in enumerate(labels.items()):
                z = top+25*k
                label(132, z+16, name, 16, bold=k == 2)
                total = 0
                for m, word in enumerate(WORDS):
                    keys = sorted(t.key for t in trials if t.answer == (word,))
                    for pos, key in enumerate(keys):
                        r = data[a, key]
                        tile(247+101*m+22*pos, z, outcome(r), f"{tag} {a} {key} {word} {r['output_json']}")
                        total += r["exact"] == "True"
                label(1206, z+16, total, 17, ink, k == 2, "end")
    label(30, 940, "Separate study    /    Questions from memory", 25, bold=True)
    label(30, 970, "Bound readout. Each column covers the same context and cue across three instructions.", 17, muted)
    keys = [t.key[8:] for t in ep.panel() if t.task == "silence"]
    for i, seed in enumerate(ep.SEEDS):
        x = 24+i*405
        panel(x, 995, 398, 200)
        data = load(seed)
        label(x+15, 1026, f"Seed {seed}", 18, bold=True)
        for k, (prefix, title) in enumerate([("", "One"), ("silence.", "Quiet"), ("two.", "Two")]):
            y = 1045+33*k
            label(x+15, y+17, title, 15, muted)
            for j, key in enumerate(keys):
                r = data["bound", prefix+key]
                kind = outcome(r)
                glyph, color = PALETTE[kind]
                xx = x+71+j*17+(4 if j >= 9 else 0)
                hint = escape(f"{seed} {prefix}{key} {r['output_json']}")
                svg.append(f'<g><title>{hint}</title><rect x="{xx}" y="{y}" width="15" height="23" '
                           f'rx="3" fill="{color}"/>')
                label(xx+7.5, y+16, glyph, 13, "#101C2D", True, "middle")
                svg.append("</g>")
        complete = sum(all(data["bound", p+k]["exact"] == "True" for p in ("", "silence.", "two."))
                       for k in keys)
        label(x+15, 1176, f"All three correct     {complete} / 18", 17, teal, True)
    label(30, 1233, "For Quiet, a learned immediate EOS is exact. A missing event always fails.", 16, muted)
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    folder = cli.parse_args().directory
    (folder/"binding.svg").write_text(render(folder), encoding="utf-8")
