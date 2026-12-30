# V32 — независимые локальные ролевые касательные

V20 общий ролевой bridge (даже при неизменной identity projection) создаёт избыточную близость разных identities одной роли. V29 показал масштабируемый local projection в 64D, но общая learned axis не перенеслась на строгом independent held. V32 сохраняет sparse identity slot и стабильный hashed identity anchor; **роль преобразуется в своей локальной касательной каждой identity**, не в общей глобальной оси. `h = sqrt(.75)*a ± sqrt(.25)*b_ref`, `b_ref⊥a`, same-ref opposite-role cosine ровно .5. Native64 интерфейс и norm/angle .35 сохраняются; неизвестная identity stock passthrough. Local fixed строит независимую детерминированную ось; local adaptive .25 смесь с наблюдаемой TRAIN role difference одной identity; deranged тот же размер и алгоритм с назначением контраста другого ref, no hidden target. Все role/ref данные поставлены наблюдаемой literal source grammar, не learned role induction.

## Масштабная структурная механика (НЕ физический native scale)

512 виртуальных identities, 523264 cross-ref role pairs. Global fixed p99 cosine .48149, max .74021; local fixed p99 .28995, max .54582. Same identity pair cosine .5 в обоих. Это конструктивно снимает хвост общей ролевой близости, не гарантирует коллизии нуля в нативном CA3/Mesh, и не measured energy gain.

## 96 действительных pristine native source q, detached fixed comparison

Использованы те же source-disjoint seeds4051/4057/4073 и actual first cleanup q из V29. Все 96 original source_cue delivered tensors взяты из frozen actual source raw prefixes и независимо воспроизведены точным исходным G11 SHA anchor/.35 transport byte-for-byte; не реконструкция отсутствующего сигнала. В каждом seed local adaptive/deranged используют ровно 8 TRAIN q (4 pairs), ни одного held. 24 held new partner/grammar raw sources, nearest среди 8 **literal role×identity TRAIN q**; дополнительно один centroid двух TRAIN ролей на identity, target не используется. Initial q actual, преобразованные V32 outputs только detached.

| mode | role-key positive /24, 4051;4057;4073 | identity-centroid positive /24 |
|---|---|---|
| raw |8;7;8|7;6;4|
| actual source cue |23;23;24|21;20;20|
| global fixed |23;24;24|23;23;24|
| local fixed |24;24;24|23;23;24|
| local adaptive |24;24;24|23;24;24|
| local deranged |24;24;24|23;24;24|

Local fixed supports all role-key retrievals with stable identity geometry, while source cue already near ceiling. Median role-key margin local fixed .0937/.0752/.0994 versus global fixed .0763/.0517/.0793 and actual source cue .1000/.1122/.1026. **No adaptive specificity:** local adaptive is equal to local deranged in all role-key and centroid success counts; median adaptive .0988/.0741/.1031 vs deranged .0988/.0711/.1017. Local fixed has no direct advantage over source cue in median role-key margin across all cohorts, despite one-two extra detached correct retrievals. This is data for architecture selection, not native acquisition or efficacy. Internally stable identity/role partition and lower cross-ref cosine tail in structural stress are reasons to prioritize fixed local charts for future independent tests rather than ever-more-global adaptive bridge. Actual V20 and V22 causal results remain distinct.

Independent detached audit 576 output vectors (96×6), 432 held decisions, exact source q/score-independent nearest margin arithmetic, max norm error2.11e−8 and angle9.91e−9. 3/3 tests, exact result/gzip/log replay, raw e79e9014711957a2186b178f365f26adcd5157bcfa1c24d4db2fb34e9d8d5f2c. No native owner, no release, no default change.
