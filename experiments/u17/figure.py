"""Reproduce the two predictions on the same deterministic trajectory."""
from hkb.temporal import rms
from .demo import example


def render():
    job, monitor, original, current, observed = example()
    paper, ink, muted = "#f8fafc", "#132e45", "#4b6478"
    teal, orange, grid = "#007969", "#b74717", "#ccdae5"
    doc = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="580" viewBox="0 0 1160 580">',
           '<title>HKB 17. Обнаружение смены направления скрытого процесса</title>',
           '<desc>Изменение на шаге 16 обнаружено тремя независимыми проверками. '
           'Обновлённый прогноз совпадает с измерениями в пределах допуска.</desc>',
           f'<rect width="1160" height="580" fill="{paper}"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=16, color=muted, weight=400, side="start"):
        doc.append(f'<text x="{x}" y="{y}" text-anchor="{side}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{msg}</text>')

    def line(x, y, u, v, color=grid, width=1, dash="none"):
        doc.append(f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" fill="none" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(x, y):
        doc.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{paper}" '
                   f'stroke="{teal}" stroke-width="2.2"/>')

    def fmt(x, decimals=3):
        return f"{x:.{decimals}f}".replace(".", ",").replace("-", "−")

    def x(i):
        return 84+33*i

    def y(v):
        return 294-149*v

    label(32, 41, "На шаге 16 один из трёх скрытых процессов изменил знак", 25, ink, 700)
    label(32, 73, "Синтетический опыт 17300   /   Связи, восстановленные по вмешательствам", 16)
    g = job.graph
    label(32, 113, "B → C", 22, ink, 700)
    label(120, 113, fmt(g.edges[1][2]), 22, teal, 700)
    label(284, 113, "C → A", 22, ink, 700)
    label(369, 113, fmt(g.edges[2][0]), 22, teal, 700)
    label(550, 113, "Влияние B на A через C", 18, ink, 600)
    label(807, 113, fmt(g.total[1][0]), 22, teal, 700)
    label(1127, 112, "Прямой связи нет", 16, muted, 400, "end")
    line(32, 134, 1128, 134)
    label(32, 166, "Отклик целевого закона", 17, ink, 700)
    line(417, 160, 452, 160, orange, 3, "7 4")
    label(462, 166, "Без обновления")
    line(666, 160, 701, 160, teal, 3)
    label(711, 166, "После контроля")
    dot(933, 160)
    label(948, 166, "Измерение")
    doc.append(f'<rect x="{x(15.5)}" y="185" width="548" height="277" fill="#e4f2ee"/>')
    for level in (.5, 0., -.5, -1.):
        line(77, y(level), 1110, y(level), grid, 2 if level == 0 else 1)
        label(64, y(level)+5, fmt(level, 1), 14, muted, 400, "end")
    for step in (8, 16, 24):
        line(x(step), 185, x(step), 462, teal if step == 16 else grid, 1.5, "4 5")
    for i, decision in enumerate(monitor.history):
        count = len(decision.controls)
        label(x(i*8)+10, 201, f"{count} "+("проба" if count == 1 else "пробы"),
              15, teal if count > 1 else muted, 700)
    for j in range(len(original)-1):
        line(x(j), y(original[j]), x(j+1), y(original[j+1]), orange, 3, "7 4")
        line(x(j), y(current[j]), x(j+1), y(current[j+1]), teal, 2.8)
    for j, v in enumerate(observed):
        dot(x(j), y(v))
    for j in (0, 4, 8, 12, 16, 20, 24, 28, 31):
        label(x(j), 486, j, 15, teal if j == 16 else muted, 700 if j == 16 else 400, "middle")
    line(32, 504, 1128, 504)
    label(32, 548, "RMS на 32 шагах", 18, ink, 700)
    label(267, 548, "Без обновления  "+fmt(rms(original-observed), 6), 18, orange, 700)
    err = rms([a-b for a, b in zip(current, observed)])
    label(625, 548, "После контроля  "+fmt(err, 6), 18, teal, 700)
    label(1127, 548, "Допуск 0,03", 16, muted, 400, "end")
    return "\n".join(doc+["</g></svg>"])


if __name__ == "__main__":
    print(render())
