"""Reproduce the two question sets on the same response, without hidden targets."""
import numpy as np
from .demo import example


def render():
    w, _, _, _, _, runs = example()
    x = np.asarray(w.block(3).sample.inputs)
    f = runs[0].original.full.family
    if f.models != runs[1].original.full.family.models:
        raise ValueError("the illustration requires identical formulas")
    _, delta = f.route(x)
    paper, ink, muted, grid = "#f8fafc", "#162d42", "#4b6478", "#d5e0e9"
    amber, teal, blue = "#b54b1d", "#007667", "#7396bc"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="498" viewBox="0 0 1160 498">',
           '<title>HKB 15. Как прошлый опыт изменил выбор четырёх проб</title>',
           f'<rect width="1160" height="498" fill="{paper}"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=15, color=muted, weight=400, side="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{side}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{msg}</text>')

    def line(x, y, u, v, color=grid):
        svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{color}" fill="none"/>')

    def spot(x, y, r, color, stroke="none"):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}" '
                   f'stroke="{stroke}" stroke-width="1.5"/>')

    label(30, 40, "Где проверить формулу", 24, ink, 700)
    label(30, 68, "Размер синей точки показывает величину поправки.")
    line(526, 24, 526, 468)
    label(565, 40, "Что показали пробы", 24, ink, 700)
    label(565, 68, "Абсолютная ошибка исходного прогноза в каждой точке")

    def xy(a, b):
        return 279+132*a, 191-132*b

    for a in (-1.5, -1, -.5, 0, .5, 1, 1.5):
        px, _ = xy(a, 0)
        line(px, 99, px, 409)
        label(px, 431, str(a), side="middle")
    for b in (-1.5, -1, -.5, 0, .5):
        _, py = xy(0, b)
        line(81, py, 477, py)
        label(68, py+5, str(b), side="end")
    for point, d in zip(x, delta):
        px, py = xy(*point)
        if 81 <= px <= 477 and 99 <= py <= 409:
            spot(px, py, 5*np.sqrt(abs(d)/.034)+1.4 if d else 1.5, blue if d else "#bed0dd")
    for run, color in zip(runs, (amber, teal)):
        for i in run.index:
            spot(*xy(*x[i]), 6.6, color, paper)
    label(44, 475, "●  случайный выбор", 15, amber, 700)
    label(271, 475, "●  максимум эффекта", 15, teal, 700)

    scale = 13200
    for v in (0., .01, .02, .03):
        px = 625+scale*v
        line(px, 106, px, 408)
        label(px, 431, f"{v:.2f}", side="middle")
    for j, (run, color) in enumerate(zip(runs, (amber, teal))):
        errors = abs(np.subtract(run.measured, run.baseline))
        for i, err in enumerate(errors):
            y = 131+j*164+32*i
            label(607, y+5, str(i+1), side="end")
            width = max(.7, err*scale)
            svg.append(f'<rect x="625" y="{y-7}" width="{width:.2f}" height="14" '
                       f'rx="2" fill="{color}"/>')
            label(max(680, 635+width), y+5, f"{err:.6f}", 14, color)
    px = 625+scale*w.parent.chart.tolerance
    svg.append(f'<path d="M{px} 106V408" stroke="{ink}" stroke-dasharray="4 4"/>')
    label(px+10, 112, "допуск 0,003", 14, ink)
    line(565, 256, 1125, 256)
    label(565, 475, "За допуском", 15, ink, 700)
    for run, color, x0 in zip(runs, (amber, teal), (747, 963)):
        count = sum(abs(np.subtract(run.measured, run.baseline)) > w.parent.chart.tolerance)
        label(x0, 475, f"●  {count} из 4", 16, color, 700)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    print(render())
