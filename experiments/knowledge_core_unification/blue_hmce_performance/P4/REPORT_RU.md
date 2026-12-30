# P4 — локализация физической доступности зон при HMCE

**Главная находка:** после нативного обучения 3389 adaptive изменяет не общую норму входа и не выраженно концентрацию его координат, а **траекторию реально активных зон**. Начальный decoder-этап у adaptive почти не дает локальных спайков; разрешение/неразрешение recovery идеально разделяется на этом малом наборе по сохранению одной ранее активной зоны. Это корреляция на одном обученном seed, не доказанная причина и не повод фиксировать номер зоны.

## Инвентарь и проверка

Только закрепленный снимок stock/adaptive/sham, три COMPLETE и три exact owner/W/clock restored arms, seed3389, order AB, pre/post-first 24 одинаковых source каждый. Отдельно A1 read-only seed3407: 80 сохраненных read rows, 16 общих source×3 режима для парной статистики. O1 — отдельно только ранее измеренная геометрия ориентации; не объединяем эти данные в независимые обученные replicas. Общий аудит 224 source rows, 906 реальных физических кадров (666 +240), по семь SHA-верифицированных тензоров каждого кадра (input/router/weights/spikes/mesh/winner/final), actual first decoder tick/window, source raw SHA, cleanup raw/selected q joins и 64D raw/presented/selected q. Цели и содержимое ответа не использовались. Повторный запуск одинаковых raw-derived metrics; gzip compact raw summary ~750KB; все pinned source hashes в summary.json. Native raw snapshot SHA c9777868… до terminal/restore третьей ветки; никакой модификации native receipts или нового native owner.

## 1. Не нехватка общей нормы, и не сильная концентрация gate

Input L2 всех 666 native кадров: .999999915–1.000000110; A1 .999999918–1.000000107. У восьми paired источников, где stock eventful, adaptive eventless, одинаковая median нативная подготовка 2 ticks и initial decoder 3 ticks; после recovery adaptive расходует 6 ticks, stock/sham median 3. Сравнение той же группы (stock/adaptive/sham):

| измеренный показатель | stock | adaptive | sham |
|---|---:|---:|---:|
| effective dimension input, last prefill |23.97|23.57|23.80|
| peak squared coordinate share, last prefill |.0834|.0961|.0881|
| effective dimension input, first decoder |23.18|25.01|22.77|
| peak squared coordinate share, first decoder |.0971|.0896|.0979|
| initial decoder gate HHI |.5017|.5016|.5003|
| prefill actual spikes median |58|51|56.5|
| initial decoder actual spikes median |72.5|0|59.5|
| source→initial decoder gate cosine |.336|.704|.562|
| initial decoder Mesh L1 frame mean median |14.19|12.63|17.20|

Effective dimension = 1/sum(p_i²), p_i = x_i²/sum(x_i²), **координаты 64D, не физические зоны**. HHI = sum(g_z²), g_z — реальные participation weights (k=2, sum≈1). Native MoE source code подает один и тот же x_ff=x_in в каждую активную колонку; w_g применяется к f_mod и VIP, а не масштабирует весь x_ff напрямую. Поэтому per-zone totals sum_t 1_{active z}||x||² и sum_t g_z||x||² — только явные exposure/participation proxies, НЕ энергия, истинная local afferent norm или интегральный нейронный ток. Actual gate vector и spike count per zone измерены, но реальный effective I_ff + I_fb, calcium/AHP, dynamic threshold, ATP/ADO и реальная afferent geometry в этих receipts отсутствуют. Нормы и gate entropy не локализуют наблюдаемую разницу сами по себе.

## 2. Зональная траектория меняется после обучения

Все24 post-first matched rows (zone IDs 0..3, суммы фактических кадров/спайков):

| режим | prefill route sequence | prefill spikes по зонам | initial decoder active ticks по зонам | initial decoder spikes по зонам |
|---|---|---|---|---|
| stock | [0,1]→[0,2] ×24 | [1392,0,0,0] | [0,84,0,84] | [0,950,0,1092] |
| adaptive | [0,2]→[1,3] ×24 | [0,1232,0,0] | [82,0,82,0] | [10,0,33,0] |
| sham | [0,3]→[0,1] или [1,2] | [0,1374,553,0] | [77,0,40,37] | [866,0,274,254] |

Initial decoder participation-weighted squared-input proxy суммы: stock [0,44.36,0,39.64], adaptive [38.90,0,43.10,0], sham [38.78,0,20.11,18.11]. Общий вход одинаковой нормы, близкие веса, но другие **зоны и локальные спайки**. Initial decoder actual Mesh zonal nominations stock6252 / adaptive164 / sham3418; final zonal contributions stock5824 / adaptive164 / sham2924, остальное преимущественно recurrent. Native state changes seen despite near-matched dose; no interpretation of larger recurrent Mesh norm as new eventful learning.

Adaptive initial decoder route [0,2] on all24. 10 rows complete initial window (4 ticks, summed 43 physical spikes; event receipt can be eventful with a small number); 14 rows require exactly three extra physical ticks:

| route in recovery | rows | additional observed spikes | interpretation |
|---|---:|---:|---|
| [1,2] ×3 |6|359, все в зоне2|eventful recovery; one prior decoder zone retained|
| [1,3] ×3 |8|0|eventless; both prior decoder zones replaced|

Sham seven recovery rows instead keep one zone [0,3]→[0,1], additional 498 actual spikes in zone0, all eventful, while thirteen start [0,2] and four start [0,3] with no recovery. Stock no recovery all24. Across post-first first-token preparation+read total 132/172/146 physical ticks stock/adaptive/sham; same native training ticks 960 each (96 lessons), scored176/182/177, applied W norm47.28/47.25/47.73, Mesh encoder dose1.4297/1.3760/1.3581, temporal .6438/.6154/.5767. These are similar budgets, not exact equality of learned local state or plasticity. Adaptive first decoder median 6 ticks vs 3.5 in both comparators. Crucially, retention of a **prefill-spiking zone** alone is not the answer: stock succeeds despite zero overlap of prefill-spiking zone0 and decoder active [1,3], adaptive all24 initially also omit its prefill-spiking zone1. Observed recovery association concerns **previous decoder active zone**, not globally forcing the strongest prefill source.

## 3. Геометрия разведения vs физическое expression

Exact source grammar ordered identities reversed, same unordered participants/query/context/template/facet; no teacher read. T=0.985 is only native merge threshold, not whole retrieval law. All12 opposite orientation pairs in 3389 raw q still cosine~.99906, 0/12 below threshold, before/after training in every arm. Actual presented q after .35 native transformation: adaptive 12/12 below (median .96307), sham12/12 (.96219), stock0/12. Post-training selected q: adaptive11/12 below (.95962), sham11/12 (.95840), stock0/12 (median1.0). Both pair members eventful: stock12/12, adaptive7/12, sham12/12. Thus exact role-swap separation **not sufficient** for native activity and no geometry specificity versus sham. A1 matched read-only 8 orientation pairs: adaptive/sham both8/8 separated, stock0/8, all regimes8/8 eventful; A1 prefill no spikes and initial decoder median 362.5/359/373.5 physical spikes. 3389 pre-train similar 362.5/360/364.5, prefill zero, all12/12 pair eventful. Different trained physiological regime rather than universally fatal angle is plausible. This is not a causal demonstration because learned states differ and cohort is small. O1 earlier minimal .25 rad separated8/8 on calibration, held4/4/novel11/12, sham equivalent; raw relation-key isolated CA3 writer separated 16 source rows without perturbation but exact opaque-source sham did likewise. The next design must preserve physical availability while controlling address geometry.

## 4. Следующий инженерный gate

1. Prioritize **separate memory address from physical drive**: relation-sensitive CA3 index/read address, actual post-cleanup 64D drive constrained toward stock physiology. Следующий G4 проверяет live Rq and Rroll(q,1), matched norm/angle, post-cleanup seam. A constrained static linear router projection can preserve instantaneous selected projection of candidate q for given current R; it does NOT guarantee actual recurrence/gate outputs because previous spikes, router state, context/neuromodulation, discrete rank ties, inhibition and recovery feed back. Require observed active zones, actual gate, afferents, local current, spikes, Mesh and full-vocab receipts in same-owner restored acute arms, not detached linear feasibility. Avoid target-driven routing or selecting an angle on held behavior. Role-pair separation and native event availability must both hold versus matched sham.
2. Separate follow-up causal diagnostic (not run): same exact trained owner checkpoint and original first window, on actual unavailable recovery branch choose top-k available route retaining one prior decoder active zone vs normal full replacement and rank-matched alternative, same k, three actual extra ticks, norm/angle and measured gate/weight/dose controls. No hardcoded zone2, no expected token, no output forcing. If retaining rank-admitted prior zone cannot be matched or supports degenerate, report abstention. Compare physical event availability and subsequent native token/EOS separately, restore exact owner. Correlation here may reflect availability of a zone rather than route selection causing it; this experiment distinguishes.
3. Missing physiological measurements: existing ZoneEventFrame.zone_afferents (capture already natively enabled), frame gate and exact global/zone neurochemical state, per-active-column actual _last_i_ff, _last_i_fb, soma/apical inhibition/current, calcium/AHP and membrane state, ATP/ADO/refractory/threshold. Capture passive detached bytes on the same tick (before mutation for effective threshold if possible, otherwise label post-state), no extra calls/ticks, same-owner receipt equality. Native agent is adding this already; do not reconstruct absent measurements or infer chemical cause from current proxies.

No new native execution, GPU, actual energy or causal intervention from this audit. Findings justify testing physiological preservation and dynamic routing, not immediately implementing dynamic compensation. Reproduce from P4 directory with PYTHONPATH on ../../blue_hmce_native, OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1, python3 audit_p4.py --native <pinned complete 3389 snapshot> --angle ../../blue_hmce_angle/results/3407.part-*.jsonl.gz --orientation ../../blue_hmce_orientation/result.json --out result.json.gz. gzip stores all per-row/raw SHA metrics; summary.json omits full per-row list, but retains all group distributions, zone totals and route pattern counts. Frozen inputs remain unchanged. SHA256SUMS covers audit, report and full compact result.
