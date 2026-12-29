# V633 — A-only contextual role crossover при фиксированном обученном W

**Статус:** native fixed-W paired crossover on 6295 complete, no production or default activation. Single causal source panel; independent replication needed.

V632 BPE/VSA аудит дал guarded dev localization 18/18 вместо 6/18, correct unrelated decline 24/24 вместо 6/24; fresh input recall 18/30 без выигрыша по сумме. Проверяем, переносится ли это на native free generations, а не только на идентификацию входного слота.

Seed 6295, исходный B inventory и V631 slab learning без изменения коэффициентов или curriculum. Bheld включает прежние 18 dev queries и 18 новых output-reserve форм, не бывших в V632 input audit, не используемых в source replay. После B4 и mixed выполнить original map evaluation → guarded expanded map evaluation → original repeat. Между ними проверены exact owner digest, named weight pins, projector SHA, hippocampal memory pin, raw original-repeat parity. Input-only context model fit исключительно из A contrast inputs 113–118 и A-only negative inputs; B fillers/labels/heldout в fit не участвуют. No output lookup/routing, no forced EOS. При guard decline используется штатный fallback, не объявлять это learned refusal. Prior V631 slab W hashes and original raw rows checked on shared dev inventory; if divergence, report within-owner result separately.

Fresh forms fixed before running: "Please give the chemical symbol for atomic number {n}.", "Element numbered {n} is denoted by which symbol?", "Which abbreviation is assigned to atomic number {n}?" (last has no learned lexical marker). Не использовать результаты резервных форм для выбора направления или обучения. Native result and limitations to be appended after verification.

## Результат 6295 (02:07:01–02:23:37 UTC)

| Stage | A original→guarded /12 | B original→guarded /36 | U original→guarded /12 |
|---|---:|---:|---:|
| B4 | 12→12 | 0→1 | 0→0 |
| mixed | 12→12 | 9→16 | 1→1 |

В mixed старые dev формы 3/18→8/18 (3,2,3 correct across three forms), новые reserve forms 6/18→8/18 (6,2,0 correct); third reserve lacks marker, remains 0/6. Open unique B18→30/36 at same W, guarded context decline6. Source memory, named mesh/router/projector pins и whole runtime owner неизменны между original/guarded/original-repeat; repeat raw evaluation rows identical baseline, W hashes и shared dev rollout rows exact V631 slab parity на обеих стадиях. Важно: named mesh matrices **отличаются от initial pre-learning state** после actual teaching, router совпадает. Это не опровергает fixed-W crossover (проверен отдельный post-training pin), но не заявляется отсутствие всех mesh dynamics при обучении.

Результат изолирует input-role coverage как причинную часть B form bottleneck на одном владельце, не просто число кредитов. Абсолютный B16/36 ещё далёк от полного знания, U1/12 не solved refusal; lexical marker не распознаёт synonyms. Нативный результат подтверждён только в рамках текущих 6 facts and forms. Следующая проверка — independent seed + disjoint fresh B identities в том же frozen-W crossover.

[AGGREGATE.json](AGGREGATE.json), raw seed JSON/NPZ, own rollback and verify. 383 selected tests +11 subtests on detached main research overlay (including 3 new V634 pure checks). Native runtime unchanged.
