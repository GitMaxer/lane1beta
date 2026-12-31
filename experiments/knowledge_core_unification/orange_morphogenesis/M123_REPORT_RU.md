# M123 — reuse сегментов по доступной пластичности
Raw shared base + CAL-selected lowrank chart, замороженный base после
роста. При новой волне оцениваем по TRAIN complement текущих
segment chart spans: допускаем reuse при ratio≥.10 и >25 free slots.
Каждый segment защищает все старые source charts своего route.
Сравнение fixed, always-new, measured geometry reuse и raw-extra reuse.
Scale calibrated first wave only. Источник activity witnessed,
не автономная классификация и не speech.

2 WISDM панели 18 domains/6 waves, 34560 physical component ticks,
19392 local branch measurements; **360/360** старых domain trace
digests exact (90/90 на arm). Mean new held local V:
fixed1.951; always-new .768; bound reuse2.557; raw-extra reuse .736.
Bound reuse совершил 5 повторных использований, 2/3 final extra
segments вместо 5/5, но на 118101 последняя волна деградировала
до18.513 V MSE (always-new .428). Raw-extra reuse ни разу не
допущен по геометрическому критерию, 5/5 новых segments.
Следовательно geometric availability сама недостаточна для
полезного обучения. M129 сравнит reuse/fresh по независимому
TRAIN participant CAL voltage, а не только по rank/null ratio.
Нет claims экономии памяти без разрешения tradeoff.
`M123_SEGMENT_REUSE_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
