# M129 — повторное использование сегмента только при независимой физической CAL
M123 геометрический ratio не гарантирует качественное обучение.
Для новых witnessed domains кандидат reuse должен сначала пройти
geometric threshold; на независимых 6 TRAIN participants fit
prospective local update на копии segment, а на 2 held-TRAIN
participants физическая branch voltage проверяется против столь
же обученного fresh segment. Выбираем reuse только если
CAL error ≤110% fresh. Затем refit на полном TRAIN. HELD не выбирает
route, старые current spans остаются protected.

2 WISDM панели, 26496 physical component ticks, 21738 local
measurements (включая явно учтённые prospective CAL).
90/90 старых domain trace digests exact для каждого arm.
| policy | mean new held V | late waves3–5 | final segments |
|---|---:|---:|---|
| always-new | .768 | .780 | 5 / 5 |
| geometric reuse | 2.557 | 4.114 | 2 / 3 |
| physical-CAL reuse | .854 | .953 | 4 / 3 |

CAL разрешил 3 повторных использования из 8 evaluated growth
opportunities, сэкономил 3 extra segments относительно 10,
удержал рост средней HELD ошибки до ~11.3% (не guaranteed 10%,
CAL не HELD). По сравнению с geometric reuse V уменьшился
около 3×, особенно failure118101 last wave18.513→.524.
Prospective CAL имеет вычислительную цену, зато не требует
безусловно увеличивать ёмкость или принимать геометрически
возможный, но физически плохой reuse. No runtime energy/RSS claim.
`M129_CAL_REUSE_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
