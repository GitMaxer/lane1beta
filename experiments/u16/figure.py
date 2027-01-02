"""Reproduce the two interventions and the preregistered exceedance."""
from .demo import example


def render():
    contest, ruling, forecast, hidden, _ = example()
    paper, ink, muted, grid = "#f8fafc", "#122f48", "#4b6478", "#cedce6"
    teal, blue, amber = "#087968", "#284eba", "#a73f12"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="576" viewBox="0 0 1160 576">',
             '<title>HKB 16. Две пробы и предсказание нового максимума</title>',
             '<desc>Из 25 кандидатов остался один. В точке 11 измерено 1,4305 при прогнозе 1,4309.</desc>',
             f'<rect width="1160" height="576" fill="{paper}"/>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, msg, size=16, fill=muted, weight=400, side="start"):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{side}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{fill}">{msg}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, dash="none"):
        lines.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" fill="none" '
                     f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(x, y, r, color, stroke="none"):
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
                     f'stroke="{stroke}" stroke-width="2"/>')

    def num(value, digits=4):
        return f"{value:.{digits}f}".replace(".", ",")

    label(32, 41, "Как две пробы позволили предсказать новый максимум", 26, ink, 700)
    label(32, 72, "Синтетический опыт 16613   /   Шесть рядов со скрытой группировкой   /   Цель измерена отдельно")
    line(32, 93, 1128, 93)
    label(32, 128, "25", 27, ink, 700)
    label(82, 126, "исходных версий", 17)
    for i, t in enumerate(contest.trials):
        left = [300, 608][i]
        line(left-28, 109, left-28, 135)
        label(left, 128, len(t.question.predictions)-len(t.eliminated), 27, teal, 700)
        label(left+34, 126, f"после пробы {t.question.point}", 17)
    line(892, 109, 892, 135)
    label(924, 127, "z = U(x + y)", 22, ink, 700)
    line(32, 151, 1128, 151)
    label(32, 189, "Остаток целевого закона", 19, ink, 700)
    line(690, 183, 731, 183, blue, 3)
    label(743, 189, "Прогноз HKB")
    dot(926, 183, 5, paper, teal)
    label(942, 189, "Измерение")
    k = forecast.first_exceedance()
    above = ruling.peak*1.25

    def x(i):
        return 81+33*i

    def y(v):
        return 410-126*v

    for level in (-.5, 0., .5, 1.5):
        line(77, y(level), 1110, y(level), grid, 2 if level == 0 else 1)
        label(62, y(level)+5, num(level, 1), 14, muted, 400, "end")
    for value, name, color in [(ruling.peak, "Прежний максимум", muted),
                               (above, "Порог события", amber)]:
        line(77, y(value), 1110, y(value), color, 1.5, "6 5")
        label(1108, y(value)-7, name+"  "+num(value), 15, color, 600, "end")
    line(x(k), y(forecast.predicted[k]), x(k), 485, amber, 1.3, "3 5")
    for i, v in enumerate(forecast.predicted[:-1]):
        line(x(i), y(v), x(i+1), y(forecast.predicted[i+1]), blue, 3)
    for i, v in enumerate(hidden.outputs):
        dot(x(i), y(v), 4, paper, teal)
    for i in [0, 4, 8, k, 15, 19, 23, 27, 31]:
        label(x(i), 507, i, 16, amber if i == k else muted, 700 if i == k else 400, "middle")
    dot(x(k), y(hidden.outputs[k]), 9, "none", amber)
    label(x(k)+29, 243, f"Прогноз {num(forecast.predicted[k])}", 17, blue, 700)
    label(x(k)+29, 265, f"Замер {num(hidden.outputs[k])}", 17, teal, 700)
    label(32, 550, f"Первое превышение на шаге {k} при (x, y) = {forecast.rows[k]}", 17, ink, 700)
    label(1127, 550, "Шаги скрытой траектории пронумерованы с нуля", 15, muted, 400, "end")
    return "\n".join(lines+["</g></svg>"])


if __name__ == "__main__":
    print(render())
