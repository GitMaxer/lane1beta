# PURPLE — actual immutable Atlas delta API (волна 8)

## Решение: source authority остаётся Atlas, но получает неизменяемые roots

**Изолированный эксперимент**, не правит common runtime, native Ziwago,
main или multidimensional. Настоящие KnowledgeBody.write/revoke, Graph Atlas
typed Source/Entry/Pin/Evidence, реальные receipt revision CAS и HKB
256/512D codecs. Источники синтетических независимых worlds. Не внешняя
криптографическая подпись, не WAL/межпроцессный lock, не native речь/EOS,
не обучение Θ и не разрешение на действие.

Wave7 усилил полноту Atlas посредством полного identity scan после batch:
существенная защита от переписанного event/head, но сам Atlas на каждую
source operation копирует целые source/head/index dict + history tuple,
а shared reverse edge может иметь тысячи Evidence refs.

**PersistentAtlas** (atlas.py) — detached адаптер actual Atlas API с
неизменяемыми source/head/index/history/orders roots:

* Детерминированные persistent Merkle treaps (persistent.py), path-copy
  только затронутых путей. Canonical key bytes, stable priority,
  immutable slotted nodes. Ordered history хранится persistent int-key
  map, source insertion ordinal независим от address. 5 roots + epoch,
  raw/history/active/index reference counts образуют один State seal.
* В index хранятся те же actual Evidence/Pin/Entry refs, не численные
  поля или raw копии. WitnessRef привязан к действительной source
  receipt + exact observation semantic digest и историческому ordinal.
  Одна WitnessRef переиспользуется по всем actual index keys наблюдения.
  Малые ordered bucket (≤16) — immutable tuple refs, большие — path-copy
  ordered treap; переход representation сохраняет канонический digest
  и порядок. При revision удаляются строго старые exact Pin/Observation,
  новые наблюдения добавляются с истинным latest source revision ordinal.
* Исторический source/head/journal, exact active receipts, все Atlas
  identity/event/edge witness keys, order, sharing и счётчики проверяются
  в non-mutating bootstrap(owner). Старый stock Atlas retire на isolated
  owner при attach, чтобы не было двух active authorities одного owner.
  Existing live Pin/Entry/Evidence objects остаются exact identity.
  Source-head count и tombstones, source bytes, active evidence,
  index references, stale receipt и revision/group caps остаются.
* Actual register()/revoke() проверяют исходный owner handle, typed
  Source/raw spans/claim digest, expected_prior и текущий Pin согласно
  Atlas контракту. Все persistent map updates сначала staged, после
  проверок публикуется новый State путём CAS на **exact old State
  identity**; создаётся единственный внутренний Delta receipt (old/new
  root/epoch, old/new Entry refs, actual changed keys). Replay возвращает
  прежний Pin, не меняет State, receipt или epoch. Нет доверия к caller
  diff/nonce. Last receipt не содержит ссылку на полное предыдущее State;
  старые Entry остаются в одном source history.
* Gate (issuance.py) использует Wave7 precise logical mutation-key
  authorization и compact independent event→actual Pin incidence,
  но DeltaAudit вместо global identity scan на каждый успешно
  обновляемый batch **независимо восстанавливает ожидаемые path-copy
  roots из actual old/new typed receipt**. Проверяет source/head/history/
  orders exact Entry identities, index bucket membership/order,
  old unchanged Evidence refs и shared new refs. Изменённые keys
  выводятся из самих observable records; опубликованный Delta.keys
  только сверяется. Shared immutable subtrees пропускаются по identity.
  Если rehashed same-cardinality чужой event или equal-content новый
  bucket/Entry/history record, даже при том же semantic root, точная
  reference parity не проходит. Это не просто проверка доверенного
  самопровозглашённого changed-key токена.
* PersistentGuard snapshot/rollback восстанавливает exact Atlas State
  и last Delta refs, old guarded KnowledgeBody container identities,
  source journal, Pin и HKB source root; chart cache для rollback может
  очищаться как derived cache. Нет полного Atlas dict clone при rollback.
  Полный independent bootstrap при Gate admission сохранён.

Граница применимости: owner/source-only HKB, anchors фиксируются при
attach; Atlas block modifications / mint новых identity запрещены
в этой detached реализации. Public identity/parameter read сохраняют
tuple evidence, event/edge — прежний порядок Evidence и query semantics.
Private map iteration детерминирован по canonical key, не по insertion
order dict; public source_history сохраняет истинную историю изменений.
Root/content semantics и actual owner Pin identity независимы: одинаковый
semantic digest другого owner не делает его authority. Произвольная
Python reflection/base-class mutation/подмена исполняемого кода вне
этой process-local модели доверия.

## Regression suite

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest \
experiments.knowledge_core_unification.purple_hkb_persistent_atlas_jan01.test_atlas`

**19/19**, включая actual stock twin canonical roots (по отдельности
source/head/index/history/orders; HKB incidence counts/members,
geometry generation), preserved old Pin/Entry/Evidence refs и retire
stock Atlas, foreign/stale Pin, exact replay state+receipt identity,
epoch-only real new single-source receipt с тем же HKB source/M root и
unchanged page bytes, hidden equal-cardinality event replacement внутри
actual register, equal-content unrelated bucket с тем же semantic root,
equal-content unrelated source Entry/history Entry replacement, forged
Delta.keys, out-of-gate State replacement (same semantic root), direct
unmanaged actual register, source-head allocation cap after revoke,
large↔small witness bucket transition, 38-operation partial CAS exact
State/Delta/active/posting/member/Pin/ref rollback, bootstrap missing
event/history. Optional bounded sharing variant exact source/head root
alias + bucket sharing through revise/revoke/reacquire отдельно проверен.

## Fresh actual source panel, 3 modes

`bench.py`: Wave6 compact (stock Atlas), Wave7 strict-key (stock Atlas),
новый persistent Atlas strict-key Gate. Отдельный Linux child process
на world/mode, заранее rotated order, single BLAS thread. Seeds
271201 / 271203 / 271207, 128 / 1024 / **2400 actual source receipts**,
64 / 512 / 1200 qualified addresses, stock256 / Hybrid512 / Hybrid512.
Build включает фактическую регистрацию всех sources в соответствующем
Atlas (новый PersistentAtlas attach пустого HKB до записей). Cold geometry
acquire + full Gate admission отдельно.

8 операций: narrow source revise, exact replay, new insufficient
single-source (epoch/source root changes, M root invariant), cross-context
conflict/revoke, wide 48-source revise/revoke/reacquire. Narrow и wide stale
partial CAS, RSS sample. Cold/warm factual read 16 known + 16 unknown
context routes в начале/конце. Fresh independent full bootstrap from
actual Atlas после каждой операции реконструирует canonical roots;
fresh full HKB source inventory + CompleteSeal, directory SHA и
generation сверяются. Полные verification/heap-accounting вне timed phases.

**72/72 exact Atlas state roots, HKB Merkle root, geometry generation и
full source directory SHA** (24 logical steps ×3 modes), 453 receipt
operations / 447 true mutations (6 replay) на каждый mode. 13 983/13 983
unchanged descriptor checks из 14 133 total current slots на mode.
Exact cold/warm factual read fingerprints всех mode на всех checkpoints;
18 failed source batches (6/mode) вернули exact previous state/maps,
epoch/raw count и prior current. Не означает native semantic retention.

### Runtime (ms, наблюдаемые отдельные child processes)

| Actual receipts / mode | Full source build | Cold acquire | Cold gate | Source CAS | Total update/refresh/issue |
|---|---:|---:|---:|---:|---:|
| 128 compact | 38 | 90 | 81 | 58 | 327 |
| 128 strict | 30 | 55 | 63 | 93 | 396 |
| 128 persistent | 115 | 43 | 105 | 234 | 544 |
| 1024 compact | 459 | 428 | 456 | 187 | 1833 |
| 1024 strict | 537 | 534 | 712 | 269 | 2245 |
| 1024 persistent | 870 | 515 | 1066 | 333 | 1898 |
| 2400 compact | 1133 | 913 | 1175 | 379 | 3013 |
| 2400 strict | 1222 | 1155 | 1247 | 500 | 3637 |
| 2400 persistent | 1830 | 885 | 1803 | 365 | 3051 |

At 2400 actual source receipts, persistent strict source CAS 365 vs
stock strict 500 ms (−27.1%); vs compact 379 ms (−3.7%).
Wide source CAS 265 vs strict367 / compact255 ms: −27.8% relative to
strict full identity audit, +4% vs weaker compact. Total update 3051 vs
strict3637 / compact3013 ms. No consistent small/medium source speedup:
persistent source CAS 234 vs58/93 at128 and333 vs187/269 at1024.
Cold source build and admission slower at all sizes.
Overall source 932 vs compact625 / strict862 ms; total update 5493 vs
5174 / 6278 ms. Shared environment, RSS sampler overhead and child
execution variation; report crossover observation, not guaranteed threshold
or faster on every transaction. High-load stock Atlas per-source dict
copies scale with all sources/index; persistent path proofs scale with
changed observations/tree depth instead, but Python hashes/node overhead
are significant. At2400 persistent authenticates 149 real receipts
with 29 171 visited expected/ref parity paths and 24 024 actual
reported path-node allocations (small bucket transitions approximated);
wide revise/revoke/reacquire 9930/7632/10690 visited paths.
No global stock Atlas identity scan in persistent steady transaction;
ordinary HKB Memory.refresh and full cold bootstrap remain full scans.

Read cold/warm factual probes 2.5–6.4 ms all modes, no consistent
read speed improvement. For 2400 initial 16 known+16 unknown: compact
4.1/2.9ms, strict5.6/5.3, persistent3.4/2.9; final3.3/2.9,3.3/2.8,
5.6/3.1. Exact fingerprints match.

### Whole memory and logical wire

Deduplicated reachable Python heap via Wave6 accounting includes actual
owner atlas source/raw/journal, History Entries, all mapping nodes,
key encodings/digests, WitnessRefs and large bucket trees, HKB geometry,
Gate and pending state. Does not include Python allocator RSS overhead;
separate process HWM below. No retained duplicate raw authority:
same Entry objects referenced by head/source/history, exact Evidence
referenced by relevant keys; persistent order/index/digest metadata
explicitly measured.

| Current receipt count | Entire heap compact | strict | persistent |
|---|---:|---:|---:|
| 128 | 1 067 886 | 1 068 458 | 1 419 993 |
| 1024 | 8 214 533 | 8 215 105 | 11 047 164 |
| 2400 | 18 914 628 | 18 915 228 | 25 608 471 |

2400 retained heap +35.4% vs strict. **Not a memory optimization for
steady owner**; tradeoff transient update and exact local root proof.

Process high-water RSS absolute bytes includes actual construction,
geometry, timed operations and separate full verification/analysis:
128 compact46.66MB / strict46.69 / persistent46.35 (allocator noise);
1024 69.33 / 69.20 / 101.46; 2400 104.53 /104.70 /144.46 (+38% vs strict).
RSS sampled before/after and ~2ms within each individual build, acquire,
gate, source, refresh, issue, rollback, cold/warm read in raw results;
no claim that smaller transient tracked peak gives smaller total RSS.

Logical wire (not implemented restore): exact source journal/schema +
geometry + compact source issuance receipt metadata reconstructible
equally for all modes: 124 963 / 953 225 / 2 153 952 B on 128/1024/2400
receipts. If storing independent Atlas verification roots/counters too,
add fixed ~224 B; reconstruction itself requires full bootstrap.
Materialized index/source metadata uses same explicit binary
history-ordinal references for all modes, plus persistent node digests,
topologies, WitnessRef/bucket digests and order map; no double-counted raw
source data.

| Sources | Stock Atlas materialized metadata | Persistent total |
|---|---:|---:|
| 128 | 26 338 | 80 176 |
| 1024 | 212 490 | 641 680 |
| 2400 | 499 898 | 1 506 032 |

At2400 materialized Atlas metadata overhead +1 006 134 B
(18 002 persistent map/witness nodes); hypothetical entire materialized
wire ~2.654→3.660MB (+37.9%). Replaying raw source journal avoids
persisting this duplicate routing representation, but loses cold speed.
No hidden serialization or memory claim.

## Independent traced allocation panel (fresh 2400-source world)

Seed271307, Hybrid512. 48-source stale rollback, valid revise/revoke.
Tracemalloc starts freshly before each batch, stops before full
verification. True source path allocations, not RSS. Across three modes
all two valid generations have exact Atlas roots/HKB roots/generation;
factual read fingerprint equal. Additional 6 exact issued generations.

| Source allocation peak above baseline, bytes | compact | strict | persistent |
|---|---:|---:|---:|
| Cold full gate | 3 680 459 | 3 689 484 | 8 541 451 |
| Failed wide CAS rollback | 1 180 288 | 1 044 153 | 779 460 |
| Wide 48-source revise | 1 123 933 | 982 806 | 735 306 |
| Wide 48-source revoke | 683 887 | 541 602 | 436 176 |
| Cold factual read | 16 892 | 16 692 | 16 406 |

Persistent transient source peaks −34–36% vs compact and −19–25% vs
strict; full cold gate peak >2× (full independent immutable root rebuild
and full strict admission). This is a genuine causal benefit of
path-copy source/index roots and no full batch scan, not a steady
RSS/overall memory win.

## Optional bounded metadata-sharing ablation

Same exact persistent roots, no extra global cache:
when all source heads are active and exact current Entry, source/head
map roots may be the same immutable object. On a revoke the branches
separate by path-copy; after last inactive head is reacquired they
may coalesce. Per mutation ephemeral dictionary of equal bucket seal
candidates can share identical ordered WitnessRef buckets (e.g. event
key and its agent edge), only after exact ref parity; no permanent
interner. Source and HKB authority content/receipt semantics unchanged.

Matched additional child 271207/2400 sources, exact same eight
Atlas/HKB roots, geometry generations, full inventory SHA and read
fingerprints. Cold retained heap 25 608 471 → 24 626 879 B (−3.8%),
actual unique persistent nodes 18 002→15 602, materialized Atlas
metadata 1 506 032→1 388 432 B. After wide revise steady heap
25 915 645→24 969 754; wide revoke25 681 254→24 747 230; reacquire
26 158 571→25 223 848. Process high-water144.46→142.39MB.
Root-sharing saves ~one entire active source/head treap but still
significantly exceeds stock Atlas steady memory. Wall-observed build
1830→2341ms, cold gate1803→2432, source365→461, total3051→3484:
**not a speedup**, one additional child and shared execution noise,
plus exact bucket-sharing comparison overhead. Keep optional only.

## Recommendation

Do **not** make this default source authority yet. Strong experimental
candidate for strict high-load update where low transient peaks and
actual delta authentication outweigh higher retained RAM, cold boot
and Python metadata. For small/medium source churn, compact or precise
Wave7 is more economical. Before integration investigate compressed
persistent map representation (single shared root/head delta; compact
node arrays/HAMT native implementation; bounded witness vector),
incremental cold issuance without materializing duplicate state only
when actual source root bootstrap remains independently certified.
No fallback to unsafe caller-declared touched keys or removing full
initial inventory. Full native causal validation remains separate.

Raw evidence: results.jsonl, results_peak.jsonl, results_shared.jsonl.
Run bench.py and peak.py as modules with OPENBLAS_NUM_THREADS=1,
PYTHONDONTWRITEBYTECODE=1; optional shared child:
python -m experiments.knowledge_core_unification.purple_hkb_persistent_atlas_jan01.bench shared 271207 1200 512 hybrid.


verify_results.py checks all three primary worlds × three modes, trace pair and shared ablation: **86/86 exact issued Atlas/HKB generations**, 20 main/shared exact reference rollbacks +3 focused current-state rollback probes. No raw external sources or remote writes.
