"""Render target-level outcomes from all four role-space CSVs."""
import argparse
import csv
from html import escape
from pathlib import Path

from tools.probes.frontier_initiation_chart import PALETTE, outcome
from tools.probes.frontier_role_space_panel import SEEDS, WORDS, panel


def render(root):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="1030" viewBox="0 0 1240 1030" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">Ziwago lexical responses and three-role recall by target</title>',
           '<desc id="description">Two isolated word probes and four relational questions per word. '
           'Each row shows exact answers, early stops and errors for one trained instance. '
           'Full data in the companion measurement tables and CSVs.</desc>',
           '<rect width="1240" height="1030" fill="#0B1422"/>', '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=16, color="#F6FAFF", bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(msg))}</text>')

    def tile(x, y, kind, hint):
        glyph, color = PALETTE[kind]
        svg.append(f'<g><title>{escape(hint)}</title><rect x="{x}" y="{y}" width="19" '
                   f'height="23" rx="4" fill="{color}"/>')
        label(x+9.5, y+17, glyph, 14, "#101C2D", True, "middle")
        svg.append("</g>")

    label(32, 38, "ZIWAGO    /    FRONTIER 03.3.4     +     THREE ROLES", 15, "#6DE3BE", True)
    label(32, 86, "Which words survive the readout?", 36, bold=True)
    label(32, 122, "Each column groups questions by the word that should be spoken.", 20, "#CEE1F6")
    for x, kind, title in [(32, "exact", "Word and EOS"), (295, "stop", "Immediate EOS"),
                           (583, "absent", "Missing event"), (843, "other", "Other response")]:
        tile(x, 147, kind, title)
        label(x+29, 165, title)
    for i, (name, color) in enumerate(zip(("PERSON", "COLOR", "OBJECT"),
                                         ("#FFB2A7", "#90E6C7", "#96C9FF"), strict=True)):
        x = 172+315*i
        svg.append(f'<rect x="{x}" y="201" height="3" width="297" fill="{color}"/>')
        label(x+149, 229, name, 15, color, True, "middle")
    for i, word in enumerate(WORDS):
        label(216+105*i, 258, word, 17, bold=True, align="middle")
    label(1190, 258, "Exact", 16, "#AFC7DF", True, "end")
    for i, seed in enumerate(SEEDS):
        y = 273+i*172
        with (root/f"roles-{seed}.csv").open(encoding="utf-8") as file:
            data = {(r["block"], r["key"]): r for r in csv.DictReader(file)}
        svg.append(f'<rect x="26" y="{y}" width="1188" height="161" rx="15" fill="#152437"/>')
        label(46, y+25, f"Seed {seed}", 15, "#AFC7DF", True)
        for k, (arm, name) in enumerate((("before", "Lexical"), ("stock", "Stock"),
                                         ("direct", "Direct"), ("aligned", "Aligned"))):
            top, n, correct = y+36+30*k, 0, 0
            label(46, top+17, name, 16, bold=k == 3)
            for col, word in enumerate(WORDS):
                keys = ([word+".0", word+".2"] if k == 0 else
                        sorted(t.key for t in panel() if t.task == "relation" and t.answer == (word,)))
                for j, key in enumerate(keys):
                    result = outcome(data[arm, key])
                    correct += result == "exact"
                    n += 1
                    tile(172+col*105+j*23+(23 if k == 0 else 0), top, result,
                         f"{seed} {name} {word} {key} {result}")
            label(1190, top+17, f"{correct}/{n}", 17, bold=k == 3, align="end")
    label(32, 980, "Lexical shows the seen and withheld prompts. Other rows show two assignments × two cue roles.", 17)
    label(32, 1009, "Direct sends the retrieved code. Aligned maps it to a pre-speech query using nine familiar words.",
          16, "#AFC7DF")
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    folder = cli.parse_args().directory
    (folder/"role-outcomes.svg").write_text(render(folder), encoding="utf-8")
