# PURPLE — feature-selective higher-order deep law из actual HKB histories (волна 9)

## Решение: TT как закон, не как замена M и не как источник факта

Предыдущая обычная TT-компрессия произвольных HKB field tiles не прошла
квалификацию. Здесь совершенно другой носитель: **выучиваемый
высокоуровневый conditional transition law** по отдельному признаку,
который должен переноситься между новыми source-qualified цепочками.
Exact HKB geometry, source authority, Pin, ordinates и acquired facts
сохранены отдельно. Параметры law никогда не выдают target source receipt,
execution permit или существование нового факта.

Эксперимент detached, реальные KnowledgeBody/Atlas source receipts и
HKB 256/512D HybridMemory, синтетические независимые histories.
Не native Ziwago / physiology / speech / EOS, не биологическое доказательство,
не runtime и не external signature.

## Источники и причинная композиция

Fresh worlds 272201, 272203, 272207. Предварительно объявлены шесть осей:

1. phase = actual target timestamp modulo 4;
2. actual spatial context (4);
3. predicate первого observed prefix event (4);
4. predicate второго последовательного observed prefix event (4);
5. запрошенный target relation (4);
6. ordered role type target relations (2).

Размер conditional пространства 4×4×4×4×4×2 = **2048** cells. Не
заучивание одного source address. На каждую историю три реальных
последовательных события: first.right == second.left,
second.right == target.left, one scope/context, consecutive timestamps,
exact intermediate before/after fields и typed roles. Для каждого
события две независимые corroborating source groups. Fit, validation,
held-prefix и held-truth не разделяют group или entity; held facts
другого owner и более поздних timestamps (200+phase против 100/140).
Декларация фазовой периодичности и candidate feature transform —
исходная проверяемая гипотеза, не автоматически открытая физика.

Начальная fast acquisition: 128 fit +128 validation chains, 1536 genuine
source receipts. Затем +352 fit chains, итого **480 fit +128 cal =
608 source-qualified chains, 3648 actual source receipts / world**.
Held: 192 новых cells, 768 prefix receipts (два события ×2 группы)
и отдельно 384 truth receipts (никогда не используются при rank/model
selection). Остальные cells не оценивались. 192 независимых chained
requests на world, не 192 повторения одного факта.

histories.collect(owner) получает только actual source owner; проверяет
полный compact_inventory, actual observed events/ref groups, factual
forward + reverse exact fields/pins, соединяет реальную temporal/
identity chain, исключает disputed/insufficient или noncomposable
history. Feature alpha извлекается только при точной residual-проверке
observed before/after triangle weights. Fit/cal arrays строятся из этих
source-qualified образцов; synthetic generator не передаётся learner.

Для одного признака проверяем семейство
`q = (1-alpha) p + alpha R p`, где R — предобъявленная циклическая
перестановка simplex poles, alpha зависит от шести осей.
Четыре одновременно наблюдаемых признака в тех же телах:

* **8**: hidden noncommutative product of 2×2 orthogonal transition
  matrices, real low-rank higher-order coefficient. Это специально
  структурированный TT-кандидат, не подгонка произвольной геометрии.
* **17**: genuine additive/pairwise structured coefficient —
  сильный exact rule контроль должен выигрывать по простоте.
* **27**: valid mixture alpha, но независимый random на cells —
  квалифицированные source facts, нет reusable law.
* **35**: произвольный simplex target, вообще не в выдвинутом
  conditional mixture family. 608/608 содержательных source chains
  не должны принуждаться к этой law.

## Модели и бюджет

models.py: sparse observed-cell TT/MPS alternating least squares,
CP sparse ALS, balanced matrix unfolding rank completion, exact
categorical additive/pairwise regression rule, bounded sparse flat
memo + Hamming nearest interpolation. Никаких held arguments в select().
Общий cap **4096 B retained model including admission/provenance metadata**
и 30M deterministic least-square-equivalent work/family/feature, включая
rank attempts/restarts. Rank budgets зарезервированы и для поздних
feasible ranks, чтобы CP не был заведомо проигравшим от ранних low-rank
fits. Work — явная оценка design rows×columns², не измеренные физические
FLOPS; actual fit wall time и trace scratch separately. Fit used only
fit; validation MAE≤.008 AND max abs≤.035, finite domain [0,1] —
предрегистрационный допуск. Выбор среди admitted models по heap,
cal objective и deterministic family name, никогда по held outcomes.
Empirical cal residual не является гарантией для нового контекста.

Форматы факторов immutable bytes, декодируются view по требованию,
без скрытого query cache. Law admission привязан к exact source
owner/Atlas identity, epoch, feature, Spec identity, source receipt
digest и cal metadata. Подложная заменённая Spec с самостоятельно
перехешированным Law digest не проходит исходную admission capability.
Initial rejected candidates сохраняют только bounded tentative Spec
как initialization для полного нового source fit, не могут predict.
Actual new source writes инвалидируют прежнюю law; новое обучение и
validation нужны до повторного допуска.

## Независимые held результаты (final exact admission)

Проверка результатов verify_results.py; 3 worlds ×192 held.
После fresh full training model predicts 512D actual recovered prefix
state (factual witness parity; zero signal/rehashed corrupted M не
подменяется source expected value). Target truth owner доступен
только после freeze/admission. Output state оценивается по actual held
factual triangle weights, не generator target. Near-exact tolerance
max abs field error <1e-6.

| Feature/method | Admitted worlds | Held hypotheses | Near-exact | Refused by cal |
|---|---:|---:|---:|---:|
| 8 TT rank2 | 3/3 | **576/576** | **576/576** | 0 |
| 8 balanced matrix rank2 | 2/3 | 384/576 | 384 | 192 |
| 8 CP / categorical rule / memo | 0/3 each | 0 | 0 | 576 each |
| 17 exact learned pairwise rule | 3/3 | **576/576** | **576/576** | 0 |
| 17 TT rank4 | 1/3 | 192 | 0 | 384 |
| 17 CP / matrix / memo | 0/3 each | 0 | 0 | 576 each |
| 27 unstructured alpha | 0/3 each | 0 | 0 | 576 each |
| 35 arbitrary geometry | no eligible mixture fit | 0 | 0 | 576 each |

Chosen actual hypothesis lane: 576 exact-near feature8 +576 exact-near
feature17, **1152/1152 refused random/arbitrary requests** (3×192×2).
Max TT alpha cal error 6.66e-8; max held feature triangle error 3.308e-8.
Matrix held max field error 2.374e-7 on admitted two worlds. Pairwise
rule max field error 3.821e-10. TT rank4 on pairwise did once pass
empirical cal but was inferior and not chosen (field max .03234 on
held, no near-exact) — evidence against universal TT preference.
Exact known synthetic generating matrix product control:
704 raw parameter bytes, held alpha error <4.6e-15, no learning or
receipt qualification. It is an oracle upper bound, not a rival
learned source law, and no "better than exact formula" is claimed.

**144/144** additional paired checks same hypotheses across **256D/512D**
actual HKB prefix M (24 requests ×2 laws ×3 worlds), not independent
new held subjects. No inferred ordinal, target identity, target receipt,
external action permit, write-back or fact promotion; each actual
hypothesis returns only 4 exact prefix source receipts plus separate
law proof and alpha, execution_permitted=false.

## Incremental discovery / exact local exceptions

Initial 128-fit stage chose only the pairwise law in all 3 worlds.
Structured TT failed cal (non-finite/outside-domain candidates) and
did not produce admitted laws. Upon +352 source-qualified fit histories
and re-cal under the same disjoint cal set, rank2 TT admitted all 3.
Tentative previous factor state may warm-initialize optimization,
but never serves inference. This is staged receipt learning +
consolidation, **not an implementation of incremental source sample
index**: source histories are currently re-collected fully to avoid
stale training rows. No unmeasured speedup from warm-start.

Actual training revoke on one fit target red receipt in seed272201:
608→607 qualified chains, 3648→3642 receipts in surviving complete
training chains, exact source epoch and proof changed (other prefix
receipts still exist but excluded from now-unqualified chain).
Old law refused stale_law; warm refit TT+rule successfully admitted,
192/192 repeat held hypotheses each near-exact; random/arbitrary
still abstain. Same held subjects, repeat protection, not new independent
count.

Held-target exact exception lifecycle in each world:
single target witness → refuse; second actual independent source
→ observed_fact (exact target Pin/level/weights, not inferred);
arbitrary feature35 also read as exact acquired fact despite no law;
single-source conflicting correction → refuse; second revision
→ exact corrected observed_fact; revoke one then both → refuse
even though law remains valid. Bounded actual journal history
indexes target addresses (no numeric duplicate); prior revoked/disputed
address cannot silently fallback to hypothetical law, overflow fails
closed for unseen addresses. Unrelated qualified prediction unchanged
in all 3 worlds. Unknown context, wrong timestamp, wrong role, missing
prefix all refused. Independent truth owner revision cannot affect
prediction. All observed and hypothetical results action permit=false.

11/11 new tests: actual source feature selection/budget, exact source
hypothesis proof, forged rehashed admission rejected, tentative has
no inference capability, acquisition/correction/revoke, bounded exception
history, failed temporal chain join, rehashed corrupted M no source
substitution, actual revoked training chain removed, source group overlap
refused, held-truth revision no leakage.

## Model RAM / compute / actual whole system accounting

| Admitted law | Raw array bytes | Actual additional per-law heap incl admission/proof | Logical wire |
|---|---:|---:|---:|
| TT rank2 feature8 | 608 | 2 295 B | 983 B |
| Balanced matrix rank2 feature8 | 1 536 | 3 063 B | 1 902 B |
| Exact pairwise rule feature17 | 976 | 2 460 B | 1 334–1 336 B |

TT vs matrix −25.1% actual model heap, −48.3% logical wire (~60.4%
raw array count); **not whole HKB memory compression**. Actual common
calibration source authority 34.18MB, held-prefix source body 7.39MB,
512D exact geometry ~1.05–1.07MB, bounded exception index 324B,
full common retained ~42.62–42.64MB per world. Selected TT+rule
combined additional heap 4350B (shared provenance deducted).
Fit/cal extracted arrays temporary common 102 144B. Calibration raw
~3.7MB, prefix raw ~0.794MB, held-truth external evaluation owner
not model authority. No numerical target facts duplicated into TT.
Logical wire is packed model+proof, not a restore feature without
requalification of actual owner.

Deterministic actual work used feature8 TT 2.14–2.42M vs CP 29.72M
(no admission), matrix .44–.53M on successful 2 worlds (3.456M failed
third), exact pairwise rule 7.28M and memo 0 fit work. Same cap 30M,
not identical spent operations. TT full fit/rank-cal ~190–294ms,
matrix ~259–783ms, CP 413–477ms in these runs; model-only prediction for
192 held cells TT ~.176–.241ms, matrix .117–.119ms (matrix may be faster
at read), pairwise rule .492–.930ms. Full actual source+M read dominates:
held prefix+truth source qualification 2.3–2.8s/world; selected actual
4-feature predict/reject panel 11.7–12.8s/world.
No universal inference speedup; learned selective TT representation
does better than these alternatives on this sparse, high-order law.

Separate fresh seed272211 actual fit/cal-only scratch panel:
Fresh seed272211 actual 608 calibration chains, feature8 only:
tracemalloc model selection scratch peak (common fit/cal inputs already
allocated, not RSS/native BLAS workspace): TT 91 159 B, CP 269 306 B,
matrix 115 314 B, rule 1 040 353 B, memo 192 783 B. TT rank2
calibrates MAE1.35e-8, others rejected in this scratch world.
Initial tentative rank1 (128 fit) was unadmitted; after actual +352
chains, cold vs warm both use 2 350 080 LS-equivalent work. **No
warm speedup from unqualified initial tentative**. Separate real
calibration witness revocation removes one complete fit chain (607
remaining), invalidates old law; fresh cold vs previous qualified
rank2 warm refit both admit rank2 from surviving source receipts,
cal MAE1.34e-8 vs1.26e-8, work **2 345 184→1 724 400 (−26.5%)**.
This one independent revoke-control suggests useful reusable deep
initialization, not local record proof or universal warm speedup.
Trace peaks concern temporary selection arrays, with the same common
source owner and fit/cal input memory. Work estimates LS design cost,
actual fit wall time also includes calibration prediction and model
selection. Equal upper caps, not identical spent compute or a
complete FLOP model.

## Integration recommendation

Candidate research deep law, **not** replacement of the distributed
knowledge geometry, ordinary TT compression or a native/default mechanism.
Exact acquired source fields and role/context identities remain actual
HKB memory. New law can produce only separate typed hypothesis with
source provenance; admission must be independently validated on
unstructured and actual organism histories. Phase modulus, categorical
schema and cyclic mixture family explicitly predeclared; generator
deliberately structured, no claim of discovery of arbitrary time/role
semantics or biological equivalence. Conservative full-owner epoch invalidation
after any calibration mutation, no local incremental fit storage yet.

Next engineering direction: bounded source-qualified fast chain tape using
actual receipt deltas (Wave8), local chain/feature dependency closure on
revision/revoke, independent fit/cal split retention. Test source-complete
incremental sample update against full collect, count tape memory and
unknowns, preserve exact local exceptions. This is more useful than
retrying TT on arbitrary observed HKB tiles.

Raw: results_final.jsonl, results_scratch_final.json. Reproduce
python -m experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.bench,
...scratch, ...verify_results, with OPENBLAS_NUM_THREADS=1,
PYTHONDONTWRITEBYTECODE=1.
