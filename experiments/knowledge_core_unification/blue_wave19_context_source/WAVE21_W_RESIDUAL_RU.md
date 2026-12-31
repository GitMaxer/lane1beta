# Wave21 — residual credit только на последнем native W, dose sweep и независимые проверки

Важно отличать это от предыдущего глобального подавления ONSET: физиологическое наблюдение, decoder input, полные native logits, локальный transpose/Mesh credit и STOP остаются штатными. Только заключительный rank-one W update использует нормированный остаток actual ONSET read относительно причинного running mean предыдущих native ONSET reads. Не добавляются учительские признаки или shortlist. `wave21_credit_residual.py` сначала анализирует фактические сохранённые teacher reads и W updates, не устанавливая W; stock reconstruction exact, 300/300 rank-one rows на каждом из трёх source-owner seed, FP32 rounding max <4e−7. При fraction .75 probe-only (six actual token columns) CAL 11317 2→4, 11311 2→4, old probe 5→7 и 5→10 соответственно; matched-angle sham не улучшает эти счётчики. У 11303 CAL 4→4, old 12→11. Нет сертификата полной vocabulary при этом detached контрфакте, потому что остальные реальные columns не пересчитаны; это только основание для нативной проверки.

## Реальные gate-only arms, один и тот же бюджет

Каждое обучение 150 уроков/1500 тактов, 19 actual free TRAIN cases с полным словарём и EOS. Сравнения по одному и тому же seed между отдельно обученными owners; это не замороженный W. Никаких held combination результатов при отказе CAL gate. Измерена сумма фактических W deltas. `residual` и matched current-support angle sham имеют per-update rank-one norm parity с actual stock read/error ≤1.4e−6; полный applied W близок. Распределение дозы adaptive использует только предыдущие наблюдённые teacher margins, не HELD.

| Seed | Arm | Completed CAL /4 | Completed old /15 | Content /19 | EOS /19 | Actual ticks | W dose |
|---|---|---:|---:|---:|---:|---:|---:|
|11317|stock balanced|0|1|7|2|1956|50.338162|
|11317|adaptive dose|2|5|7|19|1956|50.400814|
|11317|residual .75|4|5|11|15|1956|50.270942|
|11317|same-angle sham .75|0|0|8|1|1956|50.692416|
|11317|adaptive + residual .75|2|6|8|19|1956|50.604677|
|11321|stock balanced|4|12|16|19|1956|48.966058|
|11321|residual .25|2|13|15|19|1956|48.489325|
|11321|residual .50|3|13|16|19|1956|48.802214|
|11321|residual .75|0|10|16|11|1952|48.009821|

**Причинная локализация:** на 11317 stock gold уже дважды имеет правильный первый токен, но continuation физически eventless (17/19 всего); adaptive восстанавливает EOS19/19, число content-exact остаётся 7, поэтому улучшение completed 1→7 не означает 6 новых освоенных лексических ответов. Residual .75 меняет фактические silver margins от −0.532/−0.4236 до +0.5184/+0.7103 и даёт CAL4/4; суммарные 11 content/15 EOS. Same-angle sham 0/19 completed; это подтверждённая conditional native usability на 11317. Однако **свежий native seed 11321 опровергает универсальную пригодность:** сильный stock 16/19 и 19/19 EOS; .75 сохраняет 16 верных content, но EOS падает до11, новые CAL 0/4. Более мягкие .25/.5 сохраняют EOS, но .5 лишь равен stock по общему результату, CAL ухудшен. Сложение adaptive+residual на 11317 также не даёт ожидаемой аддитивности (8/19, CAL2/4). Поэтому НЕ активировать residual всегда. Учительские STOP rank и наличие teacher events сами не гарантируют free continuation, нужен отдельный causal free-read gate на observed training/calibration cohorts и rollback при ухудшении EOS. Этот вывод напрямую противоположен простому повышению глобального gain.

Fresh pair adaptive11317 улучшает completed 1→7 под equal total dose, но не held и не общий content. На exposed11311 из первой серии adaptive 7→13 completed, CAL2→4, old5→9. Реализацию адаптивной дозы стоит сохранить как candidate, а не universal release. Независимая слабая stock11311 residual .75 подтверждается отдельным последующим arm (если завершён в окне). Никаких production runtime изменений.

Полный actual teacher trace хранится в SHA-bound raw архивах пользователя; Git evidence содержит actual native rollout, chronological compact ledger каждого отклика с hashes массивов и полное causal accounting gate. Воспроизведение `python -m experiments.knowledge_core_unification.blue_wave19_context_source.wave21_live_residual --assets ... --seed 11317 --mode residual --fraction .75 --out run.json --trace trace.jsonl --credit credit.jsonl`; режим `angle_sham`, `--adaptive-dose` и `--fraction` записываются в протоколе запуска; `wave21_analyze.py` строит gate causal ledger.
