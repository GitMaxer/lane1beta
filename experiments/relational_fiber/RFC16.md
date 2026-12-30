# RFC-16 — Counterfactual Contextual Arbitration & Semantic Genome Homeostasis

**Opt-in research implementation.** Extends RFC15 without altering its
default resident policy, capacity, checkpoint payload, learned wiring,
or native ZIWAGO runtime. No changes to main/trainer/physical synapses,
GPU kernels, or language generation.

## 1. Counterfactual contextual arbitration

RFC15 ranks charts by prior observed success in a prefix cue cell. Its
failure case: a confidently incorrect cue can displace an already reliable
chart. Confidence of a single chart is not utility of switching from
persistence.

RFC16 treats the cue proposal and persistence as two policies:

- persistence P = previously reliable full-world chart; if suspended,
  its actually usable decision is the original frozen null;
- cue C = chart suggested by the existing RFC15 cue index;
- when they disagree both charts are evaluated on the same event geometry,
  in the original two-resident budget. No extra full expert is computed.

The immutable issued ticket selects one output (or explicit abstention)
before any current outcome. Both full-world predictions were genuinely
computed, so their later losses are matched alternatives, not estimates of
an unexecuted model. The same receipt is used to score them.

Let Lp be actual persistence-policy loss (null loss if suspended), Lc cue
loss, and Ln original frozen-null loss:

    advantage = (Lp - Lc) / max(Lp, Lc, Ln, 1e-12)
    credit = clip(advantage - .025, -1, 1)

The switching charge .025 is a dimensionless engineering conservatism
penalty, **not measured metabolic energy**. Reported prediction MSE excludes
this charge. Paired regret is the raw, unnormalized chosen policy loss minus the better
of these two realized losses. The switching charge affects credit only;
paired regret is not clairvoyant whole-archive regret.

Compute a previous-world volatility trace from **full** incumbent evidence:

    v_next = .8 * v_previous + .2 * I(incumbent unreliable)

Stable context if v < .45 and not suspended; volatile otherwise. Cue
rank/confidence remains RFC15's heuristic (at least three wins, success
ratio >= .75). Within each timescale, credit uses bounded exponentially
decayed support and signed sum, both globally and separately for the 25 cue
cells:

    n_next = .85*n + 1
    s_next = .85*s + credit

A stable prior of -.15 and volatile prior of +.12 shrink the global estimate
with weight 2. A cell estimate shrinks toward that global estimate with
weight 3. This is causal discounted utility, **not** a confidence interval
or a calibrated probability. At most 52 credit entries. Dwell length is
tracked for inspection, not used as a regime label.

Choose C when the past-only estimate is positive; otherwise persist (or
abstain when suspended). When no supported cue exists, persistence applies;
when cue and persistence agree, RFC15 agreement behavior applies. A
persistence-only ablation uses the exact same resident pair but abstains
when suspended. A direct unmodified RFC15 raw-cue controller is the
matched comparison. With hot indexing and alias execution off, all
controllers evaluate identical resident charts, all prefix probes and
predictions, and update the underlying reliable-chart selection identically.
Only the issued policy differs. Thus contextual improvements are not
confounded by a larger number of experts or retrospective future selection.

## 2. Homeostasis: archived knowledge, hot index, resident computation

RFC15 default 16 charts / 48 genes stays unchanged. RFC16 explicitly
pins an opt-in outer cold archive capacity of 32 charts / 96 genes.
Underlying RFC15 payload schema is unchanged; extended capacity must be
explicitly passed when restoring the inner checkpoint. It is included in
the RFC16 checksum envelope. No global limit mutation or automatic
enlargement of the older workflow.

Three bounded levels:

1. Cold archival genotype with original immutable parameters, source
   digests, ancestry and acceptance receipts.
2. Hot index (default 6, test limit 5) of frequently/recently reliable
   functional chart classes. A class member is a representative in the
   index, not the only copy of the knowledge.
3. At most two full resident predictions per world. Hot/cold selection
   cannot enlarge that budget.

For each fully evaluated chart track successes/attempts (halve at 64),
last fully evaluated world, and last reliable world. A successful FULL
chart or newly independently calibrated birth can promote its functional
class. The least useful hot representative outside the promoted class
is evicted by the deterministic recency-weighted success utility:

    utility = (wins+1)/(attempts+2) / (1 + age_since_success/8)

Cold genotype is never deleted. When a cue/persistence conflict does not
occupy both slots, rotate a hot shadow; every fourth eligible decision
can test the least recently fully evaluated cold chart. Cue rank can
also select a cold chart directly. There is no universal starvation
bound when every decision needs the cue/persistence comparison. Prefix
scans of the whole bounded archive after prior full misses are still
available (12 probe rows, 64 dense mutation rows as in RFC15). Probes
are charged; a larger archive may increase their cost.

Cold recall is **provisional**. A narrower prefix reliability gate
max(4*calibration loss, .08*null loss, 1e-12) is used only with
homeostasis enabled (RFC15 default .20 unchanged). A favorable dormant
prefix can nominate next-world persistence, but cannot override fully
observed resident failure or erase the existing failed evidence block.
The current favorable prefix is not appended to that block. Preserve
prior failure authorization for one more world, so the revived chart
can be tested against a complete actual future; only a reliable full
world clears the accumulated block. If the full chart fails, new
independent probe rows can continue structural learning. Mixed context
blocks may still be rejected by the existing independent calibration.

This guard was added after the initial short-window stress on seed 1583
showed a false prefix revival repeatedly interrupt learning. See retained
negative evidence and development retest in the results section.
The old controller is not silently changed: probe reliability and
provisional-recall retention are opt-in hooks.

At the cold capacity limit stop births, still retain and recall existing
charts. Hot eviction is computational membership change, NOT storage
deletion, disk pagination, or proof of unbounded learning. The actual
numeric genes and charts remain loaded in the Python archival object.

## 3. Functional consolidation without semantic overwrite

Define exact affine contribution in the quantized monomial basis:

    g(x) = x @ B + z
    B = W / scale (per feature)
    z = -center @ B

Convert original IEEE-754 binary64 parameters to exact rational numbers
using Fraction. Compute coefficients and offsets exactly in real
arithmetic. Canonical chart signatures sum gain-weighted rational
coefficients and offsets over typed feature IDs. Equivalent signatures
can occupy one hot class; **original IDs, null biases, calibration loss,
ancestry, and confidence evidence remain separate**. Equivalent functions
do not establish equivalent semantic truth or provenance.

For gene execution, only consider same-schema/pin and identical feature
tuples. Direction hash proposes candidates; explicitly verify each
rational slope equality, rather than treating a digest as mathematical
proof. For genes with proportional nonzero affine slopes,

    g_target(x) = r * g_representative(x) + shift

Require bounded |r| in [1/16,16], ordinary conditioning and a conservative
binary64 forward-error envelope <= 1e-9 on the complete bounded quantized
feature domain. Refuse extreme parameters, zero slopes, near-collinearity
without exact proof, or unsupported geometry. The envelope uses absolute
magnitude of weighted terms, roundoff and rational-to-float coefficient
conversion; it is an engineering finite-precision bound under ordinary
binary64 operations, not a formally verified compiler/hardware proof.

Before replacing any computation, compare reconstructed target
contributions with original ones in three **distinct closed worlds**;
use the original during verification. The results are numerical
preservation receipts, not fitted labels. Activate the alias only on a
subsequent issue. During verified execution evaluate the representative
once per shared selected set, reconstruct the alias with its affine
transform, and audit original execution on the scheduled 16-world boundary when
applicable, and on the next actual alias use once 16 worlds have elapsed since
the last audit. Legacy receipts without an audit cursor are checked on their
next use while their existing serialized bytes remain readable. The new
optional cursor is written only after an actual closed audit; older RFC16
readers reject this extended receipt, so use the hardened restore for new
snapshots. RFC15 inner checkpoint bytes are unchanged. If audit exceeds the bound, use the original in that
same issue and revoke the alias at closure. Revoked aliases cannot
silently reactivate. Dormant prefix evaluation remains original; no
unsupported savings assumed there.

Original gene and chart objects are immutable and always retained.
Consolidation eliminates redundant executions, not original
parameters from the archive. Rounded reconstructed predictions may
differ by a few binary64 ulps; original-calibration metadata stays
unchanged. No approximate merging of genuinely different functions or
learned semantic equivalence is permitted by this version.

## 4. Persistence and reproducibility

RFC16 outer canonical JSON checkpoint pins inner canonical RFC15 state,
explicit cold limits, paired credit, volatility, dwell, hot index,
full-world activity, probe buffer through the inner snapshot, numerical
alias receipts, and revocation. Derived chart classes, exact affine
proofs and compiled plans are reconstructed from immutable source.
Scopes and numerical receipt bounds are checked on restore; an issued
live ticket cannot be serialized. A digest is an integrity/replay guard,
not authenticity against untrusted rehashed evidence.

Local backward migration of three actual RFC15 final checkpoints
(1423/1429/1451) is exact: canonical inner bytes unchanged, seven charts
and five genes per source, exact RFC16 outer restore. Recorded in
rfc15-migration.json in the evidence archive. The default RFC15
constructor/restore still use 16/48; no old checkpoint must be rewritten.

Python 3.12.16 and NumPy 2.3.5 locally, single BLAS thread; CI Python 3.11.

    python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/homeostasis_audit.py --out rfc16-homeostasis.json --checkpoint-dir rfc16-checkpoints

Independent --section policy and --section capacity runs can save
their own results; evidence is written before quality gates so a failed
experimental gate does not erase the results. Pilot option excludes
1511/1513 from final metrics. Policy seeds 1531/1543/1553; after the cold
recall fix, new independent capacity seeds 1597/1601. Initial short-
window 1571/1583 and development retest 1583 excluded from final capacity
aggregate. Roles are provided anonymous 12-role bindings; actual vectors
realize noisy synthetic Gram relations, not observed natural language.

## Results — final independent audit

All 301 relational-fiber unit/regression tests passed. The full audit
exited zero. Three policy trials (1531, 1543, 1553) comprise 567 closed
worlds / 45,360 events per policy; archive, resident orders, full predictions
and geometric work are matched across the policies. 234 eligible paired
comparisons; 189 exact midstream checkpoint continuations.

| Policy | Mean issued MSE | Covered worlds | Cumulative raw paired loss regret | Cue chosen / eligible |
| --- | ---: | ---: | ---: | ---: |
| RFC15 raw cue | 2.104546 | 523/567 | 457.1124 | 234/234 |
| RFC16 adaptive | 1.632491 | 522/567 | 189.4574 | 156/234 |
| Persistence | 2.404796 | 465/567 | 620.4592 | 0/234 |

Each policy performed 427,856 geometric pair products, 140,396 motif
products, 126,224 gene rows and 1,224 probe rows. MSE fell 22.43% versus
raw cue and 32.11% versus persistence. Raw paired loss regret fell 58.55%
versus raw cue. The switching-cost proxy is applied to credit only; neither
reported raw paired regret nor MSE includes that charge. These counters do not include the relatively small controller,
receipt, checkpoint and indexing overhead, and do not establish wall
clock or energy savings.

| Regime | Raw cue MSE | Adaptive MSE | Persistence MSE |
| --- | ---: | ---: | ---: |
| Stable | 1.252456 | 0.418944 | 0.459973 |
| Rapid | 2.139060 | 2.292438 | 4.080946 |
| Deceptive stable | 2.311657 | 0.551509 | 0.302206 |
| Rapid return | 2.991070 | 3.088759 | 3.882346 |

Raw cue still wins on rapid transitions and nominal hints; persistence
wins on deceptive stable and corrupted hints. Missing hints produce
identical outcomes. No claim of pointwise dominance.

Separate capacity audit: independent seeds 1597 and 1601, 456 closed
worlds / 36,480 events per variant, eighteen new signed mixtures per
seed. Three roots learned from actual RFC14/RFC15 geometric experience.

| Variant | Archive per seed | Issued MSE | Covered worlds | Pair products | Probe rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| RFC15 default | 16 | 3.623742 | 154/456 | 388624 | 3624 |
| RFC15 expanded cap only | 20 | 3.484799 | 185/456 | 416112 | 3616 |
| RFC16 hot/cold | 21 | 3.411547 | 192/456 | 399136 | 3312 |

Both RFC16 trials retain all 21 laws with just three genes, all 18 births
use recombination, five hot index classes and two full residents.
Each has 22 hot evictions, 24 promotions, six cold revivals and three
old-root recall episodes; 45 exact restorations per seed (21 with
nonempty learning state). Worst per-law archive oracle MSE: 0.010289
and 0.010317; this is retrospective best-in-archive accuracy, NOT online
issued MSE. Compared to equal expanded capacity, online MSE is down 2.10%,
pair products down 4.08%, probe rows down 8.41%; motif products and gene
rows rise slightly. The small sample and mixed counters do not prove a
generalizable speed or memory reduction. Cold charts remain in RAM.

Development failure is retained: seed 1583 initially found only 19
charts and worst retrospective oracle MSE about 2.04; a falsely reliable
short prefix interrupted a new-law failure block. Stricter provisional
cold recall and retaining the failure evidence until closed-world
verification corrected the same seed to 21 charts / 3 genes and
worst oracle MSE below 0.0089. This development retest is not part of the
fresh seed aggregate. The initial result and retest are preserved as
separate evidence, not silently replaced.

Alias fixture: one exactly affine candidate verified in three distinct
worlds, a near-but-not-exact candidate rejected, three charts grouped in
two functional classes. Maximum chart difference 1.11e-16; conservative
candidate envelope 1.063e-11. Matched 256-event kernel requires 256 gene
row evaluations plus 256 affine reconstructions versus 512 full gene-row
evaluations. This is a fixed fixture, not a 2x end-to-end speed claim.
Six exact fixture restores; the deliberately corrupted alias test
demonstrates immediate raw fallback and permanent revocation.
Three actual RFC15 checkpoint migrations retain byte-identical inner
state (seven charts/five genes each) and exact outer restoration.

## Next research stage

RFC-17 — Evidence-Guided Functional Modularization & Counterfactual
Semantic Abstraction: discover reusable shared subfunctions beyond
exact affine equality with independent held-out evidence, explicit
approximation envelopes and reversible split/merge. Allocate index and
validation capacity by measured marginal predictive benefit per unit
work. Test rare-context return, corrupted cue adaptation, out-of-family
relations and observational language windows before any native
wiring integration. Keep exact affine certification as the safe
reference and preserve the identities of every original gene.
