# Purple: автономный цикл VSA 2.0, 31 декабря 2026

Интервал 01:21–02:21 EET. Рабочая ветка multidimensional-purple.
Цель: развивать существующие A/B, independently mutable M,
причинно проверяемые операции и точное чтение. Main остаётся
e21f0cb24a883749340c5f1c8e00e31f7bf3786c: native runtime и training
деревья не изменены. Ни одной активации новых режимов по умолчанию.

## Синхронизация

- Wave14 a56e3ca0 → Purple merge 3a254558: 477 старых уникальных
  Purple paths сохранены.
- Wave15A 85c89ffa → 83864dfc: 60/60 upstream paths byte exact,
  524 независимо изменённых Purple paths сохранены; 3 пересечения
  отданы более строгим upstream guards, Purple test adapters согласованы.
- Wave15B 628fcd36 → 83cf50cf: 79/79 paths, без коллизий,
  P106 читает через то же upstream copy-on-write M.
- Wave15C eb51130d → d52ed44f: 22/22 paths byte exact, ни одного
  удаления ни из Purple, ни из upstream. Runtime/training совпадают
  с main. Upstream отчёты включены; не приписываем их native результаты
  собственным экспериментам.

## 11 итераций

| Итерация | Реальный результат | Решение |
|---|---|---|
| [P101](../purple_vsa2_joint_trajectory_p101/REPORT_RU.md) | Коррелированные варианты остаются раздельными до применения оператора; 384 сравнения, max error 2.88e−15; 6/6 ложных refresh-выводов исправлены | Opt-in joint read, не native |
| [P102](../purple_vsa2_native_relation_p102/REPORT_RU.md) | 225 проверенных actual P89 source vectors; raw75 unique, selected q7; 22/36 order collisions. Midpoint involution raw role 30/48, но ridge lower error | NO-GO, использовать для локализации |
| [P103](../purple_vsa2_source_binding_p103/REPORT_RU.md) | Source span role swap 72/72 known syntax; распределённый и flat control 216/216 per width; M-only unseen templates 24→48/72, 0 wrong, 144/144 prior retained | Candidate-only; нужен natural corpus |
| [P104](../purple_vsa2_operator_integrity_p104/REPORT_RU.md) | 12/12 coherent altered plan/Θ ранее wrong trajectory при observed fact, после защита отказывает | Upstream Wave15A stronger seal сохранён |
| [P105](../purple_vsa2_pageplan_p105/REPORT_RU.md) | Compact page inverse 18 pages, max error1.02e−14; 512D/24 cache −62.5%, compile 5.89× | Bulk-only; single read оставить прежним |
| [P106](../purple_vsa2_experience_joint_p106/REPORT_RU.md) | Настоящие ExperienceCore APIs: 6/6 recurrent synthetic M-only cycles; 6/6 ложных batch trajectory при ablation (ошибка0.1643) предотвращены; shared COW page preserved | Opt-in; независимая factual lane |
| [P107](../purple_vsa2_factor_search_p107/REPORT_RU.md) | 96/96 exact search parity; SVD pages 1207→523; dense512 1.64× vs Wave15A mask-only | После P111 не предпочитать scalar |
| [P108](../purple_vsa2_scope_role_p108/REPORT_RU.md) | GPT2 BPE exact75/75 against archived actual input; fresh authored scope failure: dream12/12 false in most panels, sparse84/120 &12 false | NO-GO; separate role/scope/fact |
| [P109](../purple_vsa2_scope_memory_p109/REPORT_RU.md) | Fixed Θ, direct loses 136/144 protected on M addition; joint 288/288 new+144/144 old. Fresh 12 markers: monolithic64 0/144; partition 2×64 restores144/144; both wider single pages144/144 | Candidate adaptive memory; no semantic claim |
| [P110](../purple_vsa2_scope_frame_p110/REPORT_RU.md) | 36/36 exposed role candidates unchanged, scope unknown→imagined; fresh144/144 scope, role outputs unchanged | Separate candidate-only frame |
| [P111](../purple_vsa2_scalar_factor_p111/REPORT_RU.md) | 32/32 exact search parity, Wave15B scalar faster in all4 workloads, far less geometry cache | **Prefer scalar**, reject P107 for search |

В сумме 24 проверенных ложных вычислительных траекторий устранены
в отдельных controlled counterfactual panels (6 refresh, 12 plan/Θ,
6 merged batched witness verification); не выдавать их за 24 разных
дефекта или за реальные пользовательские ошибки speech.

34/34 Purple test methods on combined Wave15C tree; historical named
detached suites independently executed Wave14 239/239,
Wave15A 39/39, Wave15B 38/38, Wave15C 6/6 (overlap; not independent
sample counts). Additional actual archived native inputs P102/P103
were read offline; P108–P110 used fresh authored BPE-only inputs.
Private raw P89 tensors/archives not uploaded. No new native ticks in
Purple's own experiments. Upstream Wave15C actual CPU physical
2120 ticks shows causal accessibility of M; specific gain .75 binding
advantage over matched sham did not replicate (Mesh9/12 each).
No activation. Source-qualified semantic input, genuinely novel
predicate/scope and specific physical readout are the blockers.

## Recommendation

Prioritize source-qualified external context and learned relation
orientation, jointly conditioned M under frozen Θ, exact source
verification before physical phase. Preserve separate semantic candidate,
witnessed fact, inferred trajectory and uncertainty. Compare on new
natural families plus matched sham, flat reference and rollback.
Wave15B scalar certificate for content search; P105 compact page
inverse only as optional bulk layout cache. Adaptive scope layout
growth P109 is promising but only for the explicitly witnessed
marker families, not a general language parser.

No main merge, GPU or default/native training changes.
