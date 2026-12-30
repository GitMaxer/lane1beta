# RFC-15 — Contextual Semantic Genome & Evidence-Guided Topological Recombination

**Opt-in research implementation.** Extends the RFC14 geometric code;
no native synapses, trainer, main, network-language weights, GPU kernels or
biological chemistry have been modified.

## 1. Hypothesis: preserve a learned computation, not only its coordinates

RFC14 can discover useful role-pair coordinates and nonlinear motifs; its
four-chart portfolio is deliberately bounded. A fresh chart independently
fits every selected feature again. If a new law is a composition of known
functional structures, it ought to need less independent evidence.

A **gene** is an immutable, vector-valued contribution on a sparse set of
geometric features F (the RFC14 primitives, wedges, triangles):

    g_F(x) = ((x_F - center_F) / scale_F) @ W_F

A **chart** has an offset b and scalar gains a_j over references to genes:

    y_hat(x) = b + sum_j a_j * g_j(x)

A gene contains its actual trained relative weights and normalization, not
just a name or a pointer to a feature. Negative gains are permitted.
The chart learns the viability of a combination without overwriting a gene.
It cannot express arbitrary changes in intra-gene weights or products of
gene outputs. A genuinely different law may need a mutation.

The gene address hashes schema, role snapshot, feature IDs and numeric
payload. Identical full payloads deduplicate exactly. A chart hashes its
gene IDs, gains, offset, source lineage, and calibration losses; identical
complete chart payloads can be imported once while retaining source
receipts. No approximate genetic merge or equivalence claim.

### Migrating RFC14 without rewriting its learned weights

`SemanticGenome.from_morphogenesis` imports a quiescent RFC14 portfolio.
Live tickets or partially collected structural blocks are rejected.
For each source wiring, split its feature graph deterministically into
connected components of **role endpoints**. Large connected components
stay intact, and if needed adjacent deterministic groups are packed within
the eight-reference chart budget. Component assignment depends on the
learned topology, not on generator module labels. Each imported gene
contributes the original normalized, weighted features of its component.
The imported chart carries all gains=1 and the original offset.

This is algebraic factorization with floating summation-order roundoff,
not automatic optimal functional modularization. Source model/parent
digests and source birth-receipt hashes are retained. The source remains
unchanged; its closed-world/event replay guards carry forward. Prior
cue-support and working-set state start fresh because RFC14 did not have
them. The new portfolio starts from the original imported chart.

## 2. Archive vs resident graph

The content-addressed archive is bounded by 16 charts and 48 genes.
Each chart consumes at most eight gene references, 12 features, and a
closure of 24 primitive pair IDs. Ordinary issue evaluates at most **two**
resident charts (primary plus a shadow). Compile their primitive union,
monomial union and gene union; evaluate each required item once. Plans are
derived, capped at 256 cached combinations and reset on birth. Dormant
charts remain in the archive and can be selected again. Retire/revive
events describe working-set membership, not destructive synapse pruning,
disk swapping, or deletion of parameters from RAM.

When the previous closed world failed on both resident charts, the NEXT
world can issue a bounded prefix probe of the whole archive. Reuse resident
dots, monomials, gene contributions and predictions; calculate only missing
ones. Normally the prefix contains at most 12 events and only the closed
primitive union of inherited genes. Known dormant charts can provisionally
revive after good prefix evidence. A favorable prefix cannot override an
observed **full-world resident failure**. A revived chart must show
full-world reliability later; prefix successes do not train cue support.

On capacity exhaustion stop births rather than overwrite known charts;
archive probes can still revive dormant knowledge. There is no evidence for
unlimited continual learning or globally optimal retirement.

## 3. Context-conditioned pre-outcome retrieval

A caller may supply two bounded numerical prefix measurements in [-1,1]
or no cue. Quantize to a 5x5 grid. Only closed-world, evaluated-chart
success/failure counts update a cell. A chart becomes a ranked candidate
after at least three wins and a success ratio of at least .75. Counts are
halved when total reaches 64. This is bounded heuristic credit, NOT a
calibrated probability, semantic label, or oracle regime classifier.

At issue select the best admitted chart for the cue, else the last
reliable chart; reserve the second slot for persistence if the cue
proposes another chart, otherwise rotate a shadow through the archive.
History, cue values and fixed rotation are the only inputs at issue.
No observed current-world future can select a current-world output.
A missing or unsupported cue gives no ranking. A suspended portfolio
without supported cue abstains; the evaluator charges the frozen initial
chart's null, never zero loss.

After closure assess reliability using RFC14's engineering threshold
max(4*calibration loss, .20*frozen-null loss, 1e-12). A good fully tested
chart is next-world persistence. A wrong or corrupt cue can still give a
bad current-world prediction, and a long stable regime may benefit more
from persistence than cue switching. This remains a real limitation.

## 4. Evidence-gated inheritance and mutation

When all measured resident charts fail and no dormant chart passes its
separate prefix scan, append that previously issued probe to a bounded
failure block. A reliable chart clears the block and the dense request.
Seven distinct consecutive failed probe worlds: two fit, two select,
three independently calibrate. Each world has equal total weight regardless
of row count. The current outcome cannot retroactively request additional
geometry or change which rows constitute the prefix.

**Inheritance:** fit scalar gains on the frozen vector-valued gene
contributions. Weighted residual pursuit over genes jointly across target
channels, with ridge regularization .015. Selection chooses a single
candidate using loss + .003*selection-null*gene count. Record oldest
origin chart for every inherited gene; a chart may have several parents.
Existing genes and chart bytes are immutable. Recombination has no new
gene payload.

**Matched comparator:** on the exact same measured primitive support and
fit/selection worlds, fit a free affine predictor over individual inherited
features by sparse standardized residual pursuit. The comparator is
required for every inheritance proposal; its selection and fitting work is
charged separately, not called free. Calibration is used only on the frozen
candidate, flat comparator, and incumbents. Candidate must improve the best
incumbent and fit-only null by >10%, improve fit-only null >10% on every
calibration world, and for inheritance satisfy:

    candidate_cal_loss <= flat_cal_loss + .03 * cal_null

This is an engineering noninferiority margin, not a significance test.
No alternate candidate is chosen/retuned on the calibration group.

**Mutation:** if a compact inheritance block is rejected, discard it.
Only a fresh subsequent block is allowed to measure the full pair geometry,
on at most 64 prefix events per world. Fit a new sparse wiring over all
primitives and RFC14's bounded motif catalog, split its connected
components, and append new content-addressed genes if independent
calibration passes. This is a more expensive escape hatch, not another
attempt on the same labels.

The matched `inherited_flat` ablation refits only the inherited coordinate
bank (12-row probe), with no frozen-gene gains or dense escape. The
`dense_flat` ablation starts with the same archive and router but always
measures the full geometry on novelty probes (up to 64 rows). It has a
larger measurement/evidence budget. A separate routing-disabled genome
keeps the same adaptive architecture. Actual RFC14 from the same
source checkpoint is also compared; its original four-chart cap is unchanged.

## 5. Checkpoint/integrity

The canonical SHA256 JSON checkpoint stores genes, charts, source lineage,
birth receipts, context counts, current/previous resident state, rotation
cursor, closed-world replay guard and nonempty probe buffer. Each birth
records disjoint fit/select/cal world IDs, hashes of discarded receipts,
new gene IDs, parent IDs, losses, and compute/evidence counters. Restore
checks content-addressed genes, backward parent links, matching chart IDs,
birth partition independence, calibration acceptance, capacities, scope,
and exact canonical bytes. Derived compiled plans reconstruct on restore.
Live tickets cannot be serialized. These are replay and accidental
corruption guards, not authentication of arbitrary externally supplied
labels or a proof that a maliciously rehashed log is truthful.

## 6. Reproducible experiments

Python 3.12.16 and NumPy 2.3.5 locally; CI Python 3.11. Single BLAS thread.

    python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    python experiments/relational_fiber/genome_audit.py --out rfc15-genome.json --checkpoint-dir rfc15-checkpoints
    python experiments/relational_fiber/genome_scale_audit.py --out rfc15-scale.json --checkpoint-dir rfc15-checkpoints

Three final independent seeds 1423/1429/1451; pilot seed 1409 excluded,
unit-test seed 1417 independent. 12 provided anonymous roles in 12D,
independent off-diagonal signs with positive-definite actual Gram matrices,
joint rotation, noisy future channels. Warm A is fitted by RFC13 from 24
independent worlds; B/C arise from actual RFC14 morphogenesis on 30 further
worlds. No true module labels, coefficients or future data enter the
controller. Each source produces three known connected genes.

| Law | Hidden generator structure |
|---|---|
| A, B, C | Three independently acquired modules (four features per module), including nonlinear motifs |
| D | A + B, with changed module gains |
| E | B + C, with changed module gains |
| F | A + C, with changed module gains |
| G | New cross-module pair/motif support absent from inherited genes |

Cue observations are noisy two-dimensional signals centered near phase-
dependent locations, with overlaps, wrong cues and missing cues. They
are not ground-truth labels; this is a synthetic contextual signal, not
observed speech or natural-language input.

### 426 fresh online worlds (34,080 events)

142 worlds per seed, 80 events per world; known laws, three novel
compositions and one novel topology, with returns. All scores use only
the actually issued prediction (frozen null on abstention).

| System | Mean world MSE | Active worlds | Pair measurements (including probes) |
|---|---:|---:|---:|
| Actual RFC14 | 2.237220 | 189 | 538,560 |
| RFC15 inherited-flat, no mutation | 1.670458 | 287 | 318,288 |
| RFC15 dense-flat, larger probe budget | 1.455430 | 343 | 690,624 |
| RFC15 genome, no cues | 1.340383 | 291 | 389,616 |
| RFC15 full, cue routing | 1.535221 | 323 | 387,240 |

Full RFC15 vs actual RFC14: 31.38% lower MSE and 28.10% fewer pair
measurements, including exploration; vs inherited-flat: 8.10% lower MSE
with more pair work (new-law mutation). Dense-flat MSE is lower by about
5.2% than full genome, at 78.3% more pair measurements and many more dense
probe rows (6,720 vs 2,604). No-cue genome beats cue-guided genome in
this long-phase sequence: 1.340383 vs 1.535221. No claim that all new
mechanisms help in all regimes. The matched transfer block below isolates
sharing independently of these different online trajectories.

Across all seeds, nine D/E/F charts are born by combining exactly two
older modules and adding **zero** genes. G rejects compact inheritance and
then independently mutates in each seed; all three recover the generator
support. Seven charts and five genes per archive (three inherited + two
new contributions). Every accepted child is independently calibrated.
There are 408 working-set retirements, 393 revivals (includes rotating
shadow), six prefix recalls of dormant charts. These are computational
membership transitions, not 393 new semantic memories. All earlier charts
retain their original bytes; final separate fresh-world best archived
expert MSE ranges .004956–.008179 (retrospective oracle, not the online
predictor).

Per compact proposal: 84 observed rows (24 fit, 24 selection, 36 cal),
3,360 bytes numeric probe payload for source primitive union and targets,
576 flat fit/select feature rows and 144 flat residual scores, 144
recombination gene rows and nine gene residual scores. Per dense G proposal:
448 observed rows (128/128/192), 66,304 numeric probe bytes, 242,176 flat
fit/select feature rows across 946 candidate features, 11,352 residual
scores. Counters are logical computations, not instruction counts or
end-to-end time; NumPy solves, context and checkpoint work cost extra.

### Paired few-shot transfer on independently sampled evidence

Nine separate D/E/F fitted pairs: same source archive, exactly the same
24 fitting events, 24 selection, 36 calibration. No policy-dependent
evidence differences. On 256 fresh test events per pair (2,304 total):

| Model | Held-out MSE | Fitted coefficients |
|---|---:|---:|
| Free per-feature refit on inherited bank | .0110902 | 18–20 |
| Frozen-module recombination | .0071473 | 4 |

35.55% lower test MSE on this deliberately compositional synthetic law;
about 78% fewer fitted output coefficients. All nine inheritance proposals
pass independent calibration. Shared modules were not re-estimated.
Includes no evidence of universal transfer across unrelated relations.

### Rapid randomized switching with unreliable cues

After learning, paired identical final archives (no births allowed by the
known-law experiment; assertion confirms archive unchanged) face 210 fresh
worlds, 70 per seed: shuffled A–G, 25% attempted cue corruption, 10%
attempted cue omission. Actual counts: 136 nominal, 61 corrupt, 13 missing.

| Prefix condition | Cue-guided genome | Cue-disabled genome |
|---|---:|---:|
| All (210) | 2.735493 | 4.122762 |
| Nominal (136) | 1.681501 | 3.970707 |
| Deliberately corrupt (61) | 4.813764 | 4.408178 |
| Missing (13) | 4.009977 | 4.374240 |

33.65% lower overall MSE on rapid switching, 173/210 active vs 118/210;
163,080 vs 163,664 pair measurements. The corrupted-cue subgroup is worse,
and main long-phase no-cue is better. A context index that estimates its
own evidence-dependent utility, not only chart confidence, is needed.

### Negative and persistence control

72 unrelated-noise worlds (24/seed), misleading cue location, source
archive only. Nine attempted proposals (compact then dense) all rejected,
zero new charts. Limited synthetic negative control, not a real-world false
positive bound. 141 exact periodic restart comparisons incl. 30 nonempty
evidence buffers, maximum final checkpoint 196,440 bytes. Pred/exact
receipts and bytes compared with uninterrupted replicas. 291 unit tests
(9 new), no older RFC regressions detected locally.

### Resident kernel, sharing and explicit dimensional extension

Seven charts / five genes per final archive, 11 chart-to-gene references.
Shared **numeric payload** (centers, scales, weights, gains and offsets,
fp64 only) 680 bytes vs 1,448 bytes if each referred gene were materialized
per chart: 53.04% less. Excludes IDs, graph metadata, Python memory, anchors,
checkpoints and source/training costs.

Five repeats, 400 new events/seed, two residents versus evaluating all
seven archived charts; predictions for selected charts exactly identical.
8 vs 15 primitive pair coordinates (46.67% reduction), two vs five gene
contributions. Local CPU median ratios range .92–1.12x at 12 roles:
**no reliable measured speedup** at this small size. The benchmark excludes
learning, routing, checkpointing and I/O.

Explicit diagnostic extension of 12-role/12D views to 32-role/128D:
append 20 unrelated roles, zero-pad old normalized anchors, use an explicit
injective role-pair-ID remapping, keep gene parameters unchanged. 1,200
fresh events preserve selected predictions exactly in these controls.
8 of the 496 possible pair coordinates measured by resident plans
(98.39% fewer than full coordinate materialization); all archive plans
measure 15. CPU median ratios .90–1.33x, again no consistent speedup.
This is a nonpersistent diagnostic projection, not autonomous cross-schema
alignment or evidence that arbitrary role extension preserves knowledge.

## 7. Deployment gates and next research

The source is opt-in. The archive is still finitely bounded, modularization
is a deterministic topology partition rather than learned causal discovery,
the router can misselect and no context is proven trustworthy. There is
no natural-language test, emergent role discovery in this audit, native
wiring integration, or improvement to GPU/tokens/s/whole-organism memory.

Next **RFC-16 — Counterfactual Contextual Arbitration & Semantic Genome
Homeostasis**: independently track cue usefulness versus persistence under
the same resident compute budget; adapt trust and abstention to regime
timescale, improve capacity-aware consolidation and revival, and move
toward empirical functional modularization rather than only graph
components. No destructive semantic merging without independently checked
preservation of prior functions.
