"""Plot matched results from the two published experiment trees, without Torch."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2]/"reports/research/counterfactual"


def chart(root):
    data = {"active": [], "random": []}
    for seed in (71, 83):
        d = root/f"seed{seed}"
        raw = (d/"faults.csv").read_bytes()
        if sha256(raw).hexdigest() != json.loads((d/"sweep.json").read_bytes())["files"]["faults.csv"]:
            raise ValueError("Fault inventory changed")
        for r in csv.DictReader(raw.decode().splitlines()):
            data[r["policy"]].append((seed, int(r["world"]), int(r["clean_solved_at"]),
                                      json.loads(r["solved_at_by_position"])))
    for runs in data.values():
        if [(s, w) for s, w, *_ in runs] != [(s, w) for s in (71, 83) for w in range(924)]:
            raise ValueError("Mismatched worlds")
    shared = min(len(errors) for runs in data.values() for *_, errors in runs)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" '
           'viewBox="0 0 1000 580" font-family="DejaVu Sans,sans-serif">',
           '<title>Полностью восстановленные таблицы при разных планах испытаний</title>',
           '<rect width="1000" height="580" rx="14" fill="#101d2d"/>']

    def label(x, y, value, size=17, color="#f0f5ff", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}">{value}</text>')

    label(32, 40, "LANE 1    /    ОПЫТЫ С БИНАРНОЙ СРЕДОЙ", 15, "#9cb4cd")
    label(32, 83, "Когда восстановлены все 12 операторов", 30)
    label(32, 118, "924 возможных словаря × 2 запуска. Длина полосы показывает долю точных решений.",
          17, "#b8cce1")
    colors = {"active": "#55dec1", "random": "#ffb477"}
    rows = (("Без ошибок за 12 опытов", 12), ("Без ошибок за 15 опытов", 15),
            (f"Одна ошибка на шаге 1–{shared}", 0), ("Все позиции и чистый опыт", -1))
    for j, (name, cap) in enumerate(rows):
        y = 165+92*j
        label(32, y+20, name, 16)
        for i, (policy, color) in enumerate(colors.items()):
            runs = data[policy]
            if cap > 0:
                flags = [0 < step <= cap for _, _, step, _ in runs]
            elif cap == 0:
                flags = [t > 0 for *_, errors in runs for t in errors[:shared]]
            else:
                flags = [step > 0 and all(errors) for _, _, step, errors in runs]
            count, n = sum(flags), len(flags)
            top = y-12+32*i
            label(387, top+15, ("Активно", "Случайно")[i], 15, color, "end")
            svg.append(f'<rect x="408" y="{top}" width="390" height="19" rx="3" fill="#24394e"/>')
            svg.append(f'<rect x="408" y="{top}" width="{390*count/n:.2f}" height="19" fill="{color}"/>')
            label(966, top+16, f"{count:,} / {n:,}".replace(",", " "), 17, color, "end")
    label(32, 551, "В двух нижних строках доступны до 15 опытов. Последняя строка требует успеха во всех ветвях.",
          16, "#b8cce1")
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPORT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    body = chart(args.root)
    dest = args.root/"comparison.svg"
    if args.write:
        with dest.open("x", encoding="utf-8", newline="") as out:
            out.write(body)
    elif body.encode() != dest.read_bytes():
        raise ValueError("Figure drift")
