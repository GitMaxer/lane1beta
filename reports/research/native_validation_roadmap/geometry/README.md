# P0.2 — identifiable read geometry under real SLL state drift

**Detached diagnostic only.** No W transport, inference patch, online
controller, default activation, CA3/TDR redesign, native weight intervention,
private data or hardware. Independent of Frontier 02.4 Causal Stability
Engine. Runtime source pin `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime
SHA-256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.

## Why this gate

A Procrustes fit between pre/post decoder reads can have a tiny training
residual even when an overwhelming portion of the feature coordinates is
unidentified. Choosing a particular nullspace completion and claiming that
it recovers a score or old behavior is not justified by the observed data.
The diagnostic deliberately reports an envelope over *all* orthogonal
completions of the retained subspace, without assigning one arbitrary
completion. A rank-deficient interval spanning zero is **unidentified**, not
successful restoration. This is uncertainty of a conditional geometric
model, not a statistical confidence interval or a guarantee about real
post-state behavior (actual W and read dynamics both changed).

Historical #44/interference receipt has actual score/read SHA and margin
attribution but lacks full paired read vectors/contrast vectors. It cannot
reconstruct this test. The P0 basal receipt concerns a different dynamic
vocabulary and NMDA writer; it cannot substitute for SLL. We therefore ran
fresh disposable public-BPE stock-native capture, not user checkpoints.

## Preregistered panel and capture

Fresh 4×256 Flat, Coincidence SLL feature width 516, CPU one thread, public
GPT-2 BPE vocabulary 50,257 (all actual columns registered; no shortlist).
Native `train_wave_with_neuromodulator_reward(..., training_modules=['spiking'])`
is invoked once on four A train pairs (green/yellow × cloth/lantern), then
once on four B pairs (orange/purple × bead/banner). All real teacher updates
and actual token-credit receipts are kept. First native reads are observed
before B and after B, under actual `pure_neural_generate_response` (stock
beam1/branch1, max_tokens3, declared one recovery window, fast-adaptation
release as in #44). No target, role annotation, mask or teacher prefix is
passed to the free path. We observe first empty-prefix read only for
alignment; other actual free calls and complete native outputs are retained
separately. Actual decoder input and full ordered raw logits are validated
against the native zero-bias `x @ W` operation, the native argmax and physical
window/commit receipt, via the existing verified native full-vocab observer.
Each free evaluation must restore the exact raw owner/RNG state; final fresh
owner rollback is exact. A no-event read is absent, not a zero vector.

Split fixed before any observation:

- **Fit:** seed71, four actual first-read pairs, two *whole* A cue groups
  (cloth and lantern). Equal group mass, equal row mass within group. Only
  observed paired eventful first reads enter the means and SVD.
- **Heldout family:** both seed71 ribbon cases, entirely outside the fit.
- **Heldout seed:** seed72, all six A cases; never used to fit, tune cutoff or
  select a completion. This is explicitly a cross-seed transfer stress test,
  not an assumption that differently seeded coordinates are equivalent.
- Seed71 and seed72 specified before native run. No retry/reseed or tuning on
  failed A acquisition. B training is ordinary stock native learning, not an
  intervention induced by the detached geometry solver.

Free acquisition is separate: exact content followed by learned EOS on
actual free generation. Retention denominator includes only acquired A
cases. If none acquired, retention is undefined, even with eventful paired
reads and real teacher learning; geometry remains a diagnostic.

## Mathematical contract

Let the weighted train-only means be `mu_X, mu_Y` for old/current rows X/Y.
Center each train pair. For weights equal across whole cue groups, scale
centered rows by square root of pair weight to obtain Xc, Yc. Compute
`Ycᵀ Xc = U Σ Vᵀ`. Rank fixed by `s > max(1e−12, 1e−10*smax)` in FP64;
use only retained positive columns `U_r,V_r`. For any heldout post read y and
old weight contrast `w=W_pre[:,target]-W_pre[:,rival]`,

```
yc = y - mu_Y
m = (yc U_r)(V_rᵀ w) + mu_X w + native_bias
radius = ||yc - yc U_r U_rᵀ|| * ||w - V_r V_rᵀ w||
I = [m-radius, m+radius]
```

This is the sharp closed envelope (over `O(d)` including reflections) for
orthogonal complement completions conditional on retained rank. It is not
a claim that every interior point is achievable in the one-dimensional
complement case. If numerically small positive singular directions are
truncated, the interval is conditional on that truncation, not an exact
all-positive-rank global optimum statement. `native_bias=0` is source- and
score-checked for current SLL; solver tests also exercise nonzero supplied
bias. Positive lower >1e−10 / negative upper <−1e−10 identifies sign; other
intervals are unidentified (including numerical near-zero cases). No
arbitrary rotation of the nullspace or favorable completion is computed.
The logged fit residual is the error of the *identified component only*,
not a fabricated complete full-rank solution. Raw norm, L2, cosine and Gram
relative Frobenius drift remain separate, not normalized away.

All rows use old fixed W for conditional contrast intervals. Actual old
scores and actual new scores are observed from stock native runs, plus a
separate detached fixed-old-W-on-post-read score for read-vs-W distinction.
The prespecified rivals are EOS and the other green/yellow/orange/purple
content IDs; actual strongest pre-score opponent is reported separately.
For each case, additionally evaluate every actual non-target vocabulary
contrast in bounded chunks (50,256, no output mask). Certified-positive
all lower bounds would identify a target win conditional on the retained
model; at least one certified-negative upper bound identifies a loss.
A zero-spanning contrast cannot certify either sign. Actual old/new ranks,
NLL, margins, native raw output/termination and actual event receipts are
not replaced by these conditional scores.

## Reproduction

Public externally provided BPE files under `<assets>/data/gpt2/`:
`vocab.json` SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`,
`merges.txt` SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`.
The native probe rejects mismatched runtime source and existing output file;
run pinned clean branch with source pin available in Git history. Windows
heavy tests must use `tools/limited_run.py` per AGENTS and not run heavy
training/test concurrently. The diagnostic uses one CPU thread, bounded
240 s (checks before each native operation), no saved model.

```bash
cd /path/to/lane1beta
D=reports/research/native_validation_roadmap/geometry
python -m pytest -q "$D/test_procrustes.py"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python "$D/native_probe.py" --assets /path/to/public-bpe-fixture \
 --output /tmp/geometry-seeds71-72.jsonl --max-seconds 240
```

## Measured result — negative identification gate

Run completed both predeclared seeds, **189.60 s** under the 240 s bounded
budget, CPU Torch 2.16.0+cpu, one thread. 9/9 diagnostic unit tests passed,
including exact affine full-rank recovery with bias, rank-zero, two equally
optimal complement rotations giving opposite contrast signs, ten sampled
rotated complement completions, deliberate positive-rank truncation,
whole-group/seed leakage prevention, and no-event abstention. No full repo
CI or GPU test in this experiment.

| Actual native outcome | seed71 | seed72 (map never fitted here) |
|---|---:|---:|
| A actual SLL token updates | 8 | 8 |
| B actual SLL token updates | 8 | 8 |
| Paired eventful first free reads | 6/6 | 6/6 |
| Actual A free exact content+EOS pre-B | 0/6 | 0/6 |
| Actual A free exact content+EOS post-B | 0/6 | 0/6 |
| Retention denominator | undefined | undefined |
| Old W Frobenius norm | 224.1841 | 224.1843 |
| Actual W drift Frobenius norm | 1.2276 | 1.2276 |

Across 24 separate actual free rollouts, every first read was eventful and
every observed output was exactly `""`, with immediate `learned_eos`
(decision token ID 50256); 24/24 real EOS decisions, **not content
acquisition**. Total 78 actual physical free-generation ticks verified by
native observer; max actual raw full-vocabulary score-vs-native-linear
error 0.0. Teacher training updates are real (32 across both seeds), but
this is not a successful A/B learning or retention experiment. No retry or
parameter search. Exact native owner/RNG rollback for every free evaluation
and both initial states, and no candidate mutation.

The grouped fit retained rank **3/516** (four train pairs, two cue groups).
Top singular values `0.5415904, 0.3075740, 0.02856265`, next `7.197e−16`;
cutoff `5.416e−11`. Identified-component weighted fit residual Fro `0.032155`
(vs pre centered norm `0.922056`, post `0.951999`). Train-only nullspace
radii nearly zero on those same fitted rows, not evidence of heldout
identification. Raw read norms are about 2.003–2.007 (no rescales applied).

| Split | Paired cosine range | Raw relative Gram Fro change | Unidentified vocab contrasts |
|---|---:|---:|---:|
| Seed71 fit, 4 reads | 0.97963–0.98074 | 2.207% | 0 / 201,024 (in-sample) |
| Seed71 heldout ribbon, 2 reads | 0.98010–0.98070 | 0.286% | 100,512 / 100,512 |
| Seed72 all A cues, 6 reads | 0.98013–0.98321 | 3.416% | 301,536 / 301,536 |

**Every one of 402,048 heldout target-vs-rival contrast intervals crossed
zero**, even for nearly unchanged raw Gram/cosine. Neither any robust
positive heldout target winner nor any definite losing competitor is
identified under the retained-rank completion family. Actual native
heldout target ranks are 2 before and 2 after B; actual old/new observed
scores show EOS advantage worsening, not score recovery. Example content
vs EOS margins (all scores from actual old/new W, fixed-old W-on-post
arithmetic separately):

| Cue | Actual pre | Old W × new read | Actual post | Conditional interval |
|---|---:|---:|---:|---:|
| 71 ribbon green | −0.29472 | −0.32489 | −1.34335 | [−2.63430, +1.76558] |
| 71 ribbon yellow | −0.33374 | −0.34235 | −1.34518 | [−2.54585, +1.60597] |
| 72 cloth green | −0.54512 | −0.55539 | −1.75231 | [−3.78248, +3.50128] |
| 72 ribbon green | −0.64609 | −0.65967 | −1.67078 | [−3.84065, +3.55474] |

For all eight heldout rows, old actual EOS margins were negative, actual
new EOS margins more negative. Conditional intervals still cannot identify
sign; the fixed-old-W-on-post-read numbers are not a candidate or native
retention claim. Actual rank/margin is directly observed, so do not claim
geometry has restored it merely because one possible completion would.

**No go** for inference W transport or expensive continuation based on
this diagnostic. Orthogonal alignment of 4 train anchors cannot identify
516-dimensional score geometry on these heldout reads. This is a limited
negative falsification for this panel and seeds, not a universal proof
against all orthogonal maps. Before revisiting, preregister a more diverse
train rank and mandatory acquired/free baseline; use grouped heldout sign
bounds rather than an arbitrary favorable complement. No tuning on this
negative panel and no activation.

The four ordered `receipts-*.jsonl.gz` parts contain native training credits, exact read vectors,
read/score/W hashes, actual full ordered vocabulary rankings and raw outputs,
observed physical receipts, fit U/V/means/singulars, prespecified and actual
pre-top-rival contrast vectors with intervals, per-case all-vocab aggregate
counts and exact restoration. It does **not** export the full 516×50,257 W
or every full logit vector; those were observed in memory with exact hashes
and reproduced by the pinned public run. Fixed-rival bounds are independently
reconstructible from listed raw vectors; every all-vocab aggregate is
reproducible through the pinned script. `summary.json` provides selected
numeric outcomes, individual compressed-part SHA-256 values and original raw receipt SHA-256. Concatenating the four decompressed parts in lexical order exactly reconstructs the original receipt (no model weight checkpoint included).
