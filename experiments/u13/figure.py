"""Reproduce the two panels from U13 measurements. Standard library plus NumPy."""
import numpy as np
from .demo import example


def render():
    model, test, result = example()
    archive = model.family.archive
    sample = test.sample
    obs = np.array(sample.outputs)
    predicted, _ = model.predict(sample.inputs, units=sample.units, mode=sample.mode, probe=True)
    before = abs(obs-archive.parent.model.predict(sample.inputs))
    after = abs(obs-predicted)
    tol = archive.parent.chart.tolerance
    order = np.argsort(-before)
    order = order[before[order] > tol]
    paper, ink, muted, grid = "#f8fafc", "#152c42", "#445d73", "#d5e0e9"
    blue, orange, green = "#2366c1", "#cf541b", "#05826e"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="476" viewBox="0 0 1160 476">',
           '<title>HKB 13. Две группы отклонений и перенос на новые измерения</title>',
           f'<rect width="1160" height="476" fill="{paper}"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=15, color=muted, weight=400, side="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{side}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{msg}</text>')

    def line(x, y, xx, yy, color=grid):
        svg.append(f'<path d="M{x} {y}L{xx} {yy}" stroke="{color}" fill="none"/>')

    def spot(x, y, r, color):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}"/>')

    label(32, 38, "Открытие · 86 коллизий", 23, ink, 700)
    label(32, 67, "Положение точки задают два входа. Размер — модуль ошибки.")
    label(614, 38, "Перенос · 85 новых коллизий", 23, ink, 700)
    label(614, 67, "Абсолютная ошибка по убыванию ошибки родителя")
    line(583, 24, 583, 450)
    for i in (-1, -.5, 0, .5, 1):
        x = 304+192*i
        line(x, 96, x, 384)
        label(x, 407, str(i), side="middle")
    for j in (0, .5, 1):
        y = 336-192*j
        line(64, y, 544, y)
        label(51, y+5, str(j), side="end")
    lookup = {e.index: e.delta for e in archive.events}
    for i, (a, b) in enumerate(archive.opening.sample.inputs):
        if not (-1.25 <= a <= 1.25 and -.25 <= b <= 1.25):
            continue
        d = lookup.get(i, 0.)
        color = (blue if d < 0 else orange) if d else "#acbfce"
        spot(304+192*a, 336-192*b, 8*np.sqrt(abs(d)/.023) if d else 1.6, color)
    label(61, 450, "−  ниже прогноза", 16, blue, 700)
    label(310, 450, "+  выше прогноза", 16, orange, 700)

    def xy(i, v):
        return 687+430*i/(len(order)-1), 384-288*v/.025
    for v in (0., .005, .01, .015, .02, .025):
        _, y = xy(0, v)
        line(687, y, 1117, y)
        label(672, y+5, f"{v:.3f}", side="end")
    for i in (0, 20, 40, 60, 84):
        label(xy(i, 0)[0], 407, str(i+1), side="middle")
    line(687, xy(0, tol)[1], 1117, xy(0, tol)[1], muted)
    for i, j in enumerate(order):
        spot(*xy(i, before[j]), 2.6, blue)
        spot(*xy(i, after[j]), 2.6, green)
    label(625, 450, "Родитель", 16, blue, 700)
    label(763, 450, "Дочерние", 16, green, 700)
    label(926, 450, "Порог 0,003", 16, muted)
    assert len(archive.events) == 86 and len(order) == result.performance.fixed == 85
    svg.append("</g></svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    print(render())
