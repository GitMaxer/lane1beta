# Block I — information-preserving physical code

## Prior observations and evidence

S025 compared native / lexical residual / lexical only. Native subject pairs
had identical retrieval IDs and query. Residual restored nonzero input
separation but first-token accuracy only 5/16 versus 2/16, exact generation
0/16 for both. FF diagnostic verb 13/16 versus raster/span 6/16, history 4/16
under residual. The I-06 tonic removal from S023 remains a lab opt-in, not
production. No SLL.learn or Mesh.learn in these investigations.

Independent new audit: 6 captures, 480 target rows, 2634 actual physical ticks.
445 spans had exactly ONE final selected zonal-source tick; 35 had zero; none
had two or more. This is an acquisition limitation, not proof that SNN cannot
carry timing information. Raw spikes and selected Mesh sources are distinct.

## I-A. Positional VSA, separate retrieval from language

Native query construction remains intact including CA3 retrieval and physical
priming. Let actual BPE vector v_i be normalized and let U be a fixed signed
permutation (orthogonal, seeded 20263800, independent of token ID and label).

    L = unit(sum_i v_i)                     (bag control)
    B = unit(sum_i U^i unit(v_i))            (position-bound candidate)
    LB = unit(L+B)                          (bag + order candidate)
    Q = unit(Q_native + transmit(LB))        (residual candidate)

Each application of U is only permutation and sign changes. Horner evaluates
B in O(64*N) time and O(64) working storage. Before normalization a single
position edit preserves its difference norm: ||U^i delta||=||delta||. Multiple
edits can cancel; 64D is not lossless for arbitrary sentences. Absolute
position binding can weaken generalization across shifted phrases, which is
why the bag+order arm is retained. It is positional, not a grammar parser,
semantic role labels or an answer template. Do not select by evaluation.

Archive vector-control result: swap first two different real BPE vectors in 40
unique (prompt, seed) records. Bag distance exactly zero for all; bound mean
0.92970 (min 0.64634); mixture mean 0.59845 (min 0.40679). The permutation is
not a real-language generation experiment and no downstream physics was run.

Experiment: new minimal subject/verb contrasts plus true order contrasts with
identical multiset. Use held-out paraphrase families, e.g. subject/object swap
with distinct noun pairs, not just first token I/We. Test full output vocabulary
at all positions, no token-position-specific restriction. Compare native,
lexical-only, bag+order and residual; select one by TRAIN grouped CV only.
Record raw bound and transmitted vectors because the existing phase codec may
quantize away useful differences. Probe query -> actual input -> FF ->
raster -> Mesh -> SLL at matched prefixes; count collisions and rank/margins.

## I-B. Evidence clock, not a faster membrane

Current recovery16 stops on first fresh selected source. Keep its onset,
refractory and chemistry, and continue the SAME token physically after first
source until K=2 or 4 selected physical event ticks, at most 17 total ticks.
K=1 is reference; a fixed length 17 is a cost control. In a separate matched
comparison, equalize physical opportunities and compare informative vs time-only
readout. Phase change or cap ends acquisition. If quota is unmet, record it;
no fabricated spike or suppression of valid previous selected event.
No first selected source => native abstention, never stale history emission.
Additional physical ticks change later physiology; compare identical before
image and same prefix, do not claim state equality after intervention.

`route_innovation.py` uses actual existing `present` one-tick continuation
with token_event_at_start=False, value_signal=0, min_ticks=1. It checks one
real tick per continuation and awake phase. The draft must be verified inside
the final protected runtime against actual production API before model use.
Stop if actual allocator differs; do not silently increase cap. Do not stack
native_extended or ALIF changes. All weights frozen.

## I-C. Single-decoder causal event features

Let s_i(t) be the actual binary raster per zone/cell in a physical span;
mask emission by at least one current final selected Mesh source. Zonal
spikes not selected by Mesh are allowed as feature content but never authorize
a token. Compare selected-only as a future causal ablation if necessary.

Streaming stats per cell: count c_i, first time a_i, last time l_i,
2 onset traces A_tau=sum_t exp(-t/tau)*s_i(t), and two recency traces
R_tau(t)=exp(-1/tau)R_tau(t-1)+s_i(t), tau=2,8 physical ticks. No target,
position index of output or logits in feature construction. Four banks of
128 + four scalars fit existing 516D W. Count and clock-only controls separate
identity from duration. `phase_mass` distributes every spike over neighboring
bins by triangular weights summing to one; unlike adaptive average pooling it
preserves event mass before compression. `mesh_*` uses four 64D banks from
folded native Mesh span features and four 64D banks from event features in the
same 516 vector, fixed signed folding (not learned extra head). In 2x32, event
bank folding preserves all 64 coordinates; 2x64 folds them and can collide.
All candidates share original final-source gate. For altered feature maps the
native E/T/Mesh learning rule is NOT valid without new eligibility math.
Only W frozen train-fit initially; never call SLL.learn for these features.

Archive screening: each representation has its own single ridge head.
Regularization chosen globally by leaving out an entire train template family
(each includes all subject x verb combinations), then fitting on all train.
Selection uses first+verb, total, NLL; all six configs included. Report on
previously seen development splits (192 target rows, 184 eventful):

| View | correct / 192 | first / 48 | verb / 48 | eventful NLL |
|---|---:|---:|---:|---:|
| span | 64 | 17 | 13 | 1.6881 |
| history | 53 | 15 | 10 | 1.8897 |
| old raster | 51 | 16 | 9 | 1.7455 |
| count | 70 | 18 | 14 | 1.6444 |
| clock-only diagnostic | 58 | 21 | 3 | 1.6835 |
| first latency | 60 | 14 | 12 | 1.7299 |
| dual clock | 57 | 14 | 11 | 1.7555 |
| phase mass | 53 | 16 | 10 | 1.7731 |
| Mesh+count | 61 | 17 | 11 | 1.6676 |
| Mesh+latency | 63 | 14 | 14 | 1.7322 |
| Mesh+phase | 55 | 14 | 7 | 1.7050 |

Train selector favored Mesh+latency among event/hybrid candidates (38 content,
89 total, across 288 train cross-validation rows); development did not show
superiority. Simple count had highest observed development total but DO NOT
select from those splits. Time-only can predict first tokens surprisingly
well but almost no verbs; duration is a real confound. The acquisition clock
should be examined before rejecting or deploying temporal codes. No new free
runs; do not report these diagnostic results as speech.

## I-D. Exact algebraic efficiency

Native SLL forms per-tick H E then adaptive temporal pooling P, then T:

    B = P (H E)
    z = vec(B T)

H is the actual population activity after the original final-source masking,
P is the fixed linear adaptive-average-pooling matrix for current span length,
E/T are current weights. Matrix associativity gives P(HE) = (PH)E exactly in
real arithmetic. Rate profile already depends on PH. Compute PH first only
when number of ticks N > 4; otherwise retain native projection order.
Do not cache E*T across learning/weight versions. Preserve E/T, normalization,
all tick IDs and the same feature and gate. Production `last_mesh_vector_bins`
remains B; `last_mesh_population_bins` remains PH. Lab subclass blocks learn
until parity and learning-state checks are done.

Archive real float32 NumPy audit (all 480 spans): max reorder discrepancy
8.94e-8, max difference against archived span features 2.09e-7. The number of
E matrix-vector equivalents decreases from 2634 to 1264 (52.0%), and the
N x 256 intermediate becomes at most 4 x 256 in optimized spans. This is not
measured end-to-end speedup or a Torch/GPU benchmark; production precision and
argmax margins need paired actual Torch parity, particularly near ties.

Also streaming event sketch needs O(P) state not O(NP), but research runner
still retains full evidence, so no claimed current RAM savings. A future
production fast path could retain only required audit data and bounded ledger
references, with optional high-detail diagnostics off by default.
