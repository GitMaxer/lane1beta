# CAM XLV — native CA3 связь через реальные физические разрывы наблюдений

**Статус:** explicit diagnostic, default off. Не G3.

## Механизм

Обычный CA3 sequence writer непрерывного наблюдения остаётся без изменений: каждый read сбрасывает предыдущую активацию. Для исследовательского disposable owner и самостоятельно объявленного физического плана (input hash, trajectory, ordinal) введён bounded местный след актуального native CA3 writer: последние два observed writer codes каждого пути, physical tick, input SHA, code SHA. До тика проверяются native owner/source/schedule, после настоящего ca3_store — informative writer event, exact native code, ordinary reset и неизменённая до этого sequence matrix. Если следующая наблюдаемая запись того же явно объявленного пути в пределах max_gap, выполняется только реальная sequence update, с native STDP формой:

\[
\Delta W= \frac{c p^T-0.30p c^T}{\max(1,\sum c)},\quad g=\exp(-\Delta t/\tau),\quad W' = \mathrm{clip}(0.995W+\max(12\eta,.12)g\Delta W).
\]

Diagonal zero, \(\tau=12\) native ticks, max_gap32. Не выводим хронологию из соседства. Outside gap не пишем. Matched none/fixed/decay/sham: sham использует реально наблюдавшийся другой путь, тот же elapsed time, не выдуманный code; diagnostic counterfactual only. План проверяет каждое чтение и запись; scope не stack с другими research sensory scopes.

## Фактический matched experiment

Fresh seeds89/97/101, 8 trajectories×4 actual native writer observations per seed, по одному реальному read gap между событиями, 40 additional read ticks перед ordinal2. Каждая рука: 312 фактических native training-plan ticks (включая gaps), 96 true noisy read ticks по трём seed; всего 1248 +384 actual hippocampal ticks, не whole Life. Exact native auto/assoc writer codes/weights между руками. В каждом seed 16 допустимых, 8 out-of-window истинных predecessor links, первые/последние события соответственно. 48 actual sequence writes each in fixed/decay/sham, 0 none; все 24 long-gap links blocked per active arm. Independent audit восстанавливает FP32 W на каждом physical tick и native prediction bits с actual recorded source code и actual read cue.

| Arm | Direct known next top1 /48 | Direct bit accuracy | Live noisy known next top1 /48 | Live bit accuracy | Outside/terminal nonzero drive /48 |
|---|---:|---:|---:|---:|---:|
| none | 3 | .65934 | 3 | .65934 | 0 |
| fixed | **39** | .73893 | 3 | .60270 | 48 |
| decay | **39** | .73893 | 3 | .60465 | 48 |
| sham | 3 | .58610 | 3 | .58805 | 48 |

**Негативный live результат:** в самой native transition matrix истинная явная направленность записана и отличима от wrong-context sham. Однако фактический noisy read CA3 cue не восстанавливает достаточную source identity; живой next top1 не улучшен. Outside/terminal также дают nonzero drive, поэтому это **не abstention-safe**. Не активировать. Следующий ограниченный эксперимент: independently verified source-cue recovery из actual raw input anchors, native prediction только по source code, без передачи целевого кода, и explicit outgoing-link evidence gate. Не claim биологического time constant или языковой генерализации.

Source SHA ff4fcf91b8d986588b78e1161cfefb5e4e2de3f06a7243714ee508a755633cbb. Raw [gzip](cam_phase45_native_ca3_gap_2026-12-28.json.gz) SHA 5feaa14c4dcb410a6b10f238ff335e48e53b62f62ad3300eb5b0c41fc35b2ed1; independent [audit](cam_phase45_native_ca3_gap_audit_2026-12-28.json) SHA a4048a4c10e9e268f3d71985e38b9aa7f124ceb8fc61d84ec506a141b3ad80de.

## Первичные источники

- [2026, hippocampal CA3 implements sequence learning of discontinuous episodes](https://www.nature.com/articles/s42003-026-10064-8), local excitability bridge inspiration; здесь numerical tagged trace, не буквальная модель механизма.
- [2026 CA3 connectomics](https://www.nature.com/articles/s41593-026-02388-9), patterned mossy-fiber structure and selective inhibition.
- [2026 CA3 subregions context vs stable coding](https://doi.org/10.1016/j.neuron.2026.06.010).
- [2026 sparse/structured CA3 connectivity](https://www.nature.com/articles/s41467-026-71914-x).

G3_tested=false; release_permitted=false.

Regression: CPU contracts + CAM 3314 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
