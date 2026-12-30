# G7b — реальное исправление selected-row/apical provenance, но потеря row identity в onset cue

**Итог:** исправление дефекта адресации действительно срабатывает на настоящих
native reads: выбранный CA3 row и возвращённый native apical trace теперь
согласованы. Но в данном скрытом badge source cohort правильный apical trace
не меняет ни одного фактического физического кадра, read или score. Это
строгий отрицательный причинный результат, не просто отсутствие роста exact.
Исправленная row identity не достаточна для выражения знаний через текущий
нативный SLL. Не утверждаем универсальную бесполезность апикальной обратной
связи; локализована конкретная проверенная ветвь/состояние/когорта.

## Проспективный тест

Seed3543, frozen G7b v2 runner SHA e0311d69… (passive reason diagnostics,
не изменение метода). Exact actual source relation+query gate, 8 source keys,
4 homonym hidden badge opposite pairs, 8 seen source +8 held literal
paraphrase. Arbitrary badge teacher target отсутствует в фактическом raw
тексте; source witness использует обе роли/opaque refs из literal грамматики,
не выбирает ответ. 96 настоящих keyed lessons/960 physical train ticks,
176/192 scored, 96 actual CA3 write → actual trace registrations, 8 уникальных
native rows и все8 trace status unique. Это единый acquired owner; не
сравнивается отдельное stock обучение. Четыре read-only arms на одном и том же
acquired owner/W/tick960/sidecar. Exact full actual owner rollback после
каждого чтения и arm. 16 pristine pre +64 post free observations,384 actual
physical free ticks,96 complete full-vocab score receipts.

| Post arm | Cleanup→Flat row agreement | Actual prepared witness | Native apical returned row agreement | Successful apical witnesses | Full exact | Eventful first | Immediate EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| native keyed |8/16|–|8/16|–|0/16|16/16|16/16|
| telemetry-only |16/16|16/16|8/16|opt-out16|0/16|16/16|16/16|
| apical selected witness |16/16|16/16|16/16|16/16|0/16|16/16|16/16|
| wrong-route + apical witness |16/16|16/16|16/16 (deliberately other source)|16/16|0/16|16/16|16/16|

Телеметрия исправляет 8/16 неверных row identity. В apical arm все16
native syntax queries реально подходят под порог, no threshold/lineage
refusals, все16 actual returned contexts witnessed row + native unique trace.
8/16 original global resolver rows меняются на фактически выбранный row.
В wrong-route arm источник лексически привязан к другой observed homonym
паре, не target; 16/16 selected cleanup rows действительно отличны от native,
свой native apical resolves correctly к намеренно другой строке. Это
положительный механический causal address control. Не путать with semantic
answer correctness.

**На всех четырёх arms 8/8 противоположных source pairs имеют EXACT same
50 257-score bytes**; 0/16 first-correct и exact. При сравнении каждого из
трёх controls с native для каждой из16 идентичных source rows изменилось
0/16 полных first score hashes. 80/80 aligned physical frames каждого
control byte-identical actual input, active ids, weights, spikes, Mesh,
winner, final source, router; 16/16 actual decoder component presented и read
bytes тоже fully identical. Поэтому даже правильный фактически возвращённый native trace (а также явно
другой wrong-route trace) в этой проверенной ветви не создаёт отличимого
физического/decoder input. **Апикальная обратная связь не отключена.**
Точная нативная `_language_apical_cue` (flat.py:2928) на позиции0 возвращает
сам физический `ro.w_ca3_attractors[pole_idx]` vector, не discrete row ID
и не trace token; только pos>0 использует trace[pos-1]. `_language_token_components`
действительно смешивает нормализованный cue и native SWR mapping в Mesh
upstream. Независимая actual receipt проверка: во всех4 arms 8/8 opposite
pairs одинаковые selected pole bytes, и во всех16/16 источников каждого
control selected-vector bytes exact как native, в том числе wrong-route
arm при других row IDs16/16. Таким образом отличимая discrete row authority
снова становится одинаковым физическим onset cue. Все16 immediate EOS,
нет второго decoder шага для trace-specific continuation. Это конкретный
onset representation bottleneck, а не утверждение, что apical pathway
вообще disconnected. Следующий кандидат — source-qualified onset key
независимо от target, реальный native row и нативно обучаемый writer,
не прямая подстановка нужного token.

## Контроль harness и воспроизводимость

Первая frozen v2 попытка завершила16 pristine pre panels, затем TypeError
из-за лишнего `nr` аргумента `ar.train` до входа в исходный метод. Нулевые
train ticks/writes; полный исходный raw81 rows, SHA7826aac6… сохранён
в `g7b_3543_v2_preflight_failed.*` с failure manifest. Ремонт только
`run_g7b_3543_compat.py` (SHA54811f5e…) — проверяет exact frozen v2 и
исходную 7-argument функцию; форвардит существующие аргументы без лишнего
`nr`, не меняет source, seed, controls, native policy, target, weights.
Свежий retry seed3543 воспроизвёл весь preflight81 receipt objects exact,
16/16 pristine panels и owner/W bitwise; далее native train завершён.

Final retry exit0 wall541.87s; raw40,878,669 bytes1341 lines SHA
`5bc250a7aa65a24479f1a45b53fe83e3206cbcf5aee4d7ad1ccaa07966a3441a`,
lossless packed gzip/index. `audit_g7b_provenance.py` independently verifies
actual write/trace, full scores, v2 policy, native returned apical contexts,
exact source paired physical frame comparison; raw and packed audit summary
byte-identical. `SHA256SUMS_G7B_3543` pins original v2 launch, compatibility
runner, raw failure, full successful retry and audit. CPU only; no default,
no main. Source row fix useful as correctness property, not sufficient
native learning. Do not promote as complete organism core solution.
