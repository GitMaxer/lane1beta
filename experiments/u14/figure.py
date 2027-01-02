"""Reproduce the ring example from its opening, frozen fit and withheld observations."""
import numpy as np
from .operators import learn, prepare


def render():
    book, _ = learn()
    world, runs = prepare(14200, "ring", book)
    d = runs["shared"].decision
    model = d.children[0].operator
    f = d.family
    test = world.block(4)
    s = test.sample
    result = d.transfer(test)
    x = np.asarray(s.inputs)
    y = abs(s.outputs-f.archive.parent.model.predict(x))
    rad = np.linalg.norm(x-model.center, axis=1)
    ink, muted, grid = "#132b38", "#476171", "#d4e0e5"
    teal, orange, quiet = "#00796b", "#bb5125", "#b3c5cc"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="478" viewBox="0 0 1160 478">',
           '<title>HKB 14. Кольцо отклонений и их профиль на независимой проверке</title>',
           '<rect width="1160" height="478" fill="#f8fbfc"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=15, color=muted, weight=400, side="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{side}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{msg}</text>')

    def line(x, y, u, v):
        svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{grid}" fill="none"/>')

    def spot(x, y, r, color):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}"/>')

    label(32, 38, f"Открытие · {len(f.archive.events)} отклонений", 23, ink, 700)
    label(32, 66, "Два входа. Размер точки показывает модуль ошибки.")
    label(552, 38, f"Перенос · {result.performance.fixed} исправление", 23, ink, 700)
    label(552, 66, "Модуль ошибки родителя и прогноз её величины")
    line(520, 20, 520, 455)
    for i, x0 in enumerate((-1.4, -.9, -.4, .1, .6)):
        px = 110+71*i
        line(px, 100, px, 384)
        label(px, 407, f"{x0:.1f}", side="middle")
    for j, y0 in enumerate((-1.7, -1.2, -.7, -.2, .3)):
        py = 384-71*j
        line(110, py, 394, py)
        label(99, py+5, f"{y0:.1f}", side="end")
    events = {e.index: abs(e.delta) for e in f.archive.events}
    for i, (u, v) in enumerate(f.archive.opening.sample.inputs):
        if -1.4 <= u <= .6 and -1.7 <= v <= .3:
            delta = events.get(i)
            spot(110+(u+1.4)*142, 384-(v+1.7)*142,
                 7.5*np.sqrt(delta/.025) if delta else 1.8, teal if delta else quiet)
    cx, cy = model.center
    spot(110+(cx+1.4)*142, 384-(cy+1.7)*142, 4.8, orange)
    label(58, 450, "●  отклонение", 16, teal, 700)
    label(245, 450, "●  найденный центр", 16, orange, 700)

    def xy(r, delta):
        return 635+460*r, 384-284*delta/.03

    for r in np.linspace(0, 1, 6):
        px, _ = xy(r, 0)
        line(px, 100, px, 384)
        label(px, 407, f"{r:.1f}", side="middle")
    for v in (0., .01, .02, .03):
        _, py = xy(0., v)
        line(635, py, 1095, py)
        label(625, py+5, f"{v:.2f}", side="end")
    for r, err in zip(rad, y):
        if r <= 1:
            spot(*xy(r, err), 3.2, teal)
    radius = np.linspace(0., 1., 230)
    values = abs(model.predict(np.column_stack((cx+radius, cy+0.*radius))))
    path = " ".join("%.2f,%.2f" % xy(r, v) for r, v in zip(radius, values))
    svg.append(f'<polyline points="{path}" fill="none" stroke="{orange}" stroke-width="2.6"/>')
    label(666, 128, "●  измерения", 15, teal, 700)
    label(929, 128, "━  формула", 15, orange, 700)
    label(865, 450, "Расстояние от найденного центра", 16, ink, 500, "middle")
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    print(render())
