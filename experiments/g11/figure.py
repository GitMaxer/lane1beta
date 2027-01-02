"""Reproduce the two data panels in docs/G11.svg. No plotting dependency."""
from pathlib import Path
import json
import numpy as np
from goa.transition import Transition
from .transfer import frames, axes


def render():
    root = Path(__file__).resolve().parents[2]
    score = json.loads((root/"evidence/g11/search.json").read_text())["total"]
    a, b, c, hidden = frames(32000, "shear")
    link = Transition.learn(*axes(), a, b, c)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="650" viewBox="0 0 1160 650">',
             '<title>G11. Нелинейный перенос и поиск по последствиям</title>',
             '<rect width="1160" height="650" rx="18" fill="#0c1726"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def label(x, y, value, size=17, color="#e1eaf2", weight="normal", align="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}">{value}</text>')
    label(38, 45, "G11     /     GOA", 17, "#64dbcf", "bold")
    label(38, 91, "Как меняются координаты", 31, weight="bold")
    label(1122, 87, "HKB-Ultimate    ·    Lane 1", 17, "#9cb2ce", align="end")
    parts.append('<rect x="34" y="121" width="540" height="476" rx="14" fill="#122337"/>')
    parts.append('<rect x="591" y="121" width="535" height="476" rx="14" fill="#122337"/>')
    label(58, 161, "Открытое преобразование", 21, weight="bold")
    label(58, 194, "Две системы отсчёта  ·  64 скрытые пары", 16, "#a9bed5")
    axis = np.linspace(-.75, .75, 7)
    line = np.linspace(-.75, .75, 41)
    curves = [np.column_stack((line, np.full_like(line, t)))[:, ::direction]
              for direction in (1, -1) for t in axis]
    mapped = [link.forward.frame.evaluate(curve)[1] for curve in curves]
    for i, (start, name, grid, values) in enumerate(((58, "Карта A", curves, hidden.x),
                                                   (322, "Карта B", mapped, hidden.y))):
        points = np.vstack([*grid, values])
        center = (points.min(0)+points.max(0))/2
        scale = 200/np.ptp(points, axis=0).max()
        def plot(t):
            return (np.asarray(t)-center)*[scale, -scale]+[start+112, 342]
        for j, curve in enumerate(grid):
            path = " ".join(f"{x:.2f},{y:.2f}" for x, y in plot(curve))
            hue = "#66dbcc" if j < len(axis) else "#72a0fd"
            parts.append(f'<polyline points="{path}" fill="none" stroke="{hue}" stroke-width="1.7"/>')
        for x, y in plot(values):
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.4" fill="#ffca78"/>')
        label(start+112, 488, name, 18, weight="bold", align="middle")
    label(58, 537, "Линии показывают перенос сетки из A в B.", 16, "#c4d5e7")
    label(58, 566, "Точки — измерения на новых объектах.", 16, "#ffca78")
    label(615, 161, "Точность первого кандидата", 21, weight="bold")
    label(615, 194, "Все 4 320 запросов до проверки допуска", 16, "#a9bed5")
    for j, (metric, name) in enumerate((("raw", "Исходные оси"), ("diagonal", "Веса G10"),
            ("linear", "Линейный базис"), ("solo", "Оси по отдельности"), ("joint", "Общее пространство"),
            ("groups", "Открытие групп"), ("auto", "Группы и режимы"))):
        y = 235+j*50
        fraction = score["full"][metric]/score["n"]
        color = "#62dfc6" if metric == "auto" else "#7da6f7"
        label(615, y, name, 16)
        label(1100, y, f"{100*fraction:.2f}%".replace(".", ","), 16, color, "bold", "end")
        parts.append(f'<rect x="615" y="{y+9}" width="485" height="9" rx="4" fill="#273c53"/>')
        parts.append(f'<rect x="615" y="{y+9}" width="{485*fraction:.2f}" height="9" rx="4" fill="{color}"/>')
    label(37, 629, "Синтетические данные   /   слева блок 32000   /   справа 60 миров   /   после допуска выдано 4 247 ответов", 15, "#9cb2ce")
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    print(render(), end="")
