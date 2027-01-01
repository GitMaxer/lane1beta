# Динамический native Zone Activation Pattern — prospective experiment

## Гипотеза и контроль

До сих пор нативный adaptive selection менял algebra operator plan.
Сами ZAP pages в каждом выбранном плане определял source-CAL learnt
gate с реальной ATP/ADO, но без наблюдаемого предыдущего Mesh-response
и без отдельного обучения page selection. Проверяем независимую
динамическую ZAP как управляющий сигнал **не изменяющий h**.

Prospective independent owner seeds **12209,12217**, A3/B1, native
full vocabulary 50 257, 54+12 lessons ×3 supervised native token reads.
Фиксированный algebra operator определяется на A source CAL и остаётся
тем же в B; source reader/page coefficients одинаковы во всех arms
(после B допускается обычный source FIT/CAL refit на наблюдаемых
источниках, без A native lesson replay). No held lexical target.
Все физические прогоны только после завершения текущих сравнений.

## Механизм

Базовый source gate выбирает K=3 из 8 pages; реальные ATP/ADO
меняют source ZAP веса. Новый residual action selector имеет 9
потенциальных действий: keep или заменить одну (последнюю по source
приоритету) страницу на одну из пяти неактивных. Dynamic allowed menu
строго исключает duplicate/runtime-invalid pages. При замене **ровно
те же три g веса** (новая page получает вес заменённой), K не растёт,
h immutable, весь resonance сохраняется как 8×3 до общего physical
transport. Base и candidate используют один и тот же 64D physical norm
и angle. Одинаковый installed algebra bank/selector capacity и residual
page selector во всех arms; отдельный actual page work ledger и
declared cap. Не считать K=3 одинаковым числом операций/энергии.

Previous physiological context — только фактически наблюдавшийся
eventful flag, actual native feature norm, mesh winner count, zonal
spikes предыдущего токена; обновляется после реального
language_token_components, перед следующей ZAP, сбрасывается в начале
каждого запроса. При первом токене previous state отсутствует.
Никакой predicted/teacher token ID в context или choose.
В held transient recurrence может меняться от действительных
физических событий, но numeric selector parameters и reward history
остаются frozen exact.

Delayed observed feedback: native teacher outcome читается **после**
actual forward и SLL.learn, проверяется совпадение raw predicted winner
с predicted_before_update. На наблюдаемом training EOS для каждого
действия выдаётся $.5·actual_token_success + .5·strict_observed_sequence_success$.
Это коррелированная sequence eligibility heuristic, не причинно
независимое доказательство credit каждой page. Если sequence реально
не завершилась наблюдаемым EOS, outstanding receipts abandon
без выдумывания reward. Actual strict free content + learned EOS
измеряется отдельно нативным held harness, не смешивается с reward.

## Arms

- zap_source_static — source-CAL ZAP + measured chemistry, keep всегда;
- zap_phase_only — residual adaptive action, context h+actual ATP/ADO,
  observed reward history и onset indicator; previous native physical
  state отсутствует (контроль time/phase);
- zap_recurrent — та же residual policy + causal observed previous
  native physical state;
- zap_recurrent_sham — utility derangement в каждом actual allowed
  menu с теми же K, g, installed capacity и feedback.

Source-static сильный reference gate, одинаковая нативная teaching dose.
Sham меняет assignment, не обязательно совпадает histogram замен;
это не full causal histogram-matched ZAP control. Сравнение recurrent vs
phase-only изолирует наличие дополнительного физиологического feedback
при одинаковом механизме обучения; при положительном результате
нужны дальнейшие same-owner matched/shuffled-observation тесты.
Никакой default change.

4/4 detached contract tests: one-page replacement/K/g parity и
запрет invalid menu, actual prior physical causal order и phase-only
ablation, delayed observed sequence reward/held freeze, abandon
incomplete receipt + explicit route parity. Actual native результаты
ниже.

## Реальные результаты (завершено)

Оба владельца exact rollback: 12209 6 424, 12217 6 504 actual CPU ticks,
итого **12 928**. Все 4 arms одинаковый installed budget130832 bytes,
924 actual training ticks/owner/arm, full-vocabulary 50 257; train
readout delta norms диапазон61.259–61.820 и63.053–63.165 на двух seeds.

| Arm | A complete /36 | B first /60 | B complete /60 | Native EOS /60 | Old retained | New-context B /24 |
|---|---:|---:|---:|---:|---:|---:|
| source static |23|24|24|60|13/23|9|
| phase only |21|24|17|42|6/21|8|
| recurrent |22|24|24|59|12/22|10|
| recurrent sham |22|26|25|60|13/22|10|

**Actual recurrent observations mitigate the phase-only failure, but
not enough to beat source static/sham.** Phase-only on seed12217 first
11/30 but exact4/30 due18 eventless decisions and EOS12/30;
recurrent recovers11/30 and EOS30/30, equal strong fixed and sham.
On seed12209 recurrent13/30 matches source-static13, loses sham14,
EOS29/30 vs30. No robust gain in acquisition, old retention or free
expression; one additional new-context success matches sham.

K and current g preserved exactly across *all* actual reads: train
396/396 per arm, held286/286 static,280/280 phase-only,282/282
recurrent,280/280 sham. Actual held replacements respectively0,246,
262,274. Recurrent used genuine previous physical observations at264
training and186 held positions; sham264/184; phase-only0 by design.
Observed strict teacher sequence success out of132 lessons:22/20/19/22.
Every reward was delayed until observed teacher EOS and no unresolved
tickets; there is no target ID at choice. Sham uses same allowed menu,
K/g and model capacity but not exact same replacement histogram;
therefore no claim of fully matched causal page assignment.

No new default, preserve independent source CAL ZAP. The candidate
policy learned aggressive page replacement (343/396 train and262/282
held), not demonstrated causal benefit; fixed-source baseline remained
strong. A next test should measure paired fixed-W physical alternatives
at source CAL, not infer credit from absolute success when a single
observed action may be confounded by source, physiology and sequence
phase. Native source state and full compressed receipts kept. GPU absent.
