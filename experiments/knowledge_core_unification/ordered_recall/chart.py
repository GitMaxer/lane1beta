"""Portable per-response map. No font files, browser runtime or network required."""
from html import escape

from analyze import EVENTS, READS, pairset
from audit import outcome
from design import SEEDS, TEACH

PALETTE = {
    "exact": ("#006859", "#ffffff", "✓", "Два слова и EOS"),
    "end": ("#96dccb", "#103e36", "+", "Нет остановки"),
    "early": ("#ffd291", "#5a3800", "E", "Ранний EOS"),
    "word": ("#d5cff9", "#3b287e", "2", "Ошибка второго"),
    "start": ("#f4dbdf", "#88293c", "1", "Ошибка первого"),
    "missing": ("#dce4ec", "#3b4e63", "×", "Нет события"),
}
NAMES = ("Без поворота", "Фокус", "Контроль угла", "0,125 рад", "Контроль 0,125",
         "Удержание", "Возврат к запросу", "Штатный режим")


def category(r):
    code = outcome(r)
    if code.startswith("missing"):
        return "missing"
    if code.startswith("early"):
        return "early"
    return dict(exact="exact", wrong_1="start", wrong_2="word", extra="end", repeat="end")[code]


def render(jobs):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1450" height="1220" viewBox="0 0 1450 1220">',
           '<title>Frontier 03.3.7 — оба порядка ответа</title>',
           '<rect width="1450" height="1220" fill="#f3f6fa"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x, y, s, size=16, color="#1e3348", weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')

    def box(x, y, w, h, fill, radius=4):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    def tile(x, y, name):
        color, ink, glyph, _ = PALETTE[name]
        box(x, y, 20, 26, color)
        label(x+10, y+18, glyph, 15, ink, 700, "middle")

    label(45, 45, "ZIWAGO     /     FRONTIER 03.3.7     /     FLAT 4 × 256", 16, "#006859", 700)
    label(45, 92, "Два факта в обоих порядках", 36, weight=700)
    label(45, 126, "Левая ячейка — AB, правая — BA. Пара успешна, когда в обеих ячейках стоит ✓.", 19)
    for i, name in enumerate(PALETTE):
        x = 45+i*232
        tile(x, 153, name)
        label(x+29, 172, PALETTE[name][3], 16)

    for idx, mode in enumerate(TEACH):
        y = 206 + idx*456
        box(30, y, 1390, 438, "#ffffff", 14)
        label(51, y+35, ("Обучение с обычным смешиванием", "Обучение с фокусировкой")[idx],
              22, weight=700)
        label(51, y+88, "Режим чтения", 16, weight=700)
        label(1354, y+88, "Пар / 24", 16, weight=700, anchor="middle")
        winners = [0]*len(READS)
        for k, seed in enumerate(SEEDS):
            left = 230 + k*356
            groups = jobs[seed, mode]["groups"]
            label(left+168, y+61, f"Seed {seed}", 16, "#375775", 700, "middle")
            for c, event in enumerate(EVENTS):
                x = left+c*42
                label(x+20, y+88, event, 14, "#526b81", anchor="middle")
                for a, arm in enumerate(READS):
                    top = y+104+40*a
                    for shift, order in enumerate(("AB", "BA")):
                        r = groups[arm][order+event]
                        svg.append("<g><title>"+escape(f"{seed} · {arm} · {r['key']} | {r['output']}")+"</title>")
                        tile(x+20*shift, top, category(r))
                        svg.append("</g>")
            for a, arm in enumerate(READS):
                winners[a] += len(pairset(groups[arm]))
        for a, name in enumerate(NAMES):
            label(51, y+123+40*a, name, 16, weight=700 if a == 1 else 400)
            label(1354, y+124+40*a, winners[a], 19, "#006859", 700, "middle")
    label(45, 1150, "0 — Alice, North      1 — Alice, South      2 — David, North      3 — David, South", 17, weight=700)
    label(45, 1184, "После точки указан вариант вопроса. Формы 2 и 3 отсутствовали в обучении. "
          "Знакомые факты проверялись повторно.", 16, "#526b81")
    return "\n".join(svg+["</g></svg>", ""])
