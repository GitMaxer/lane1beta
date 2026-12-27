# Native BPE context discrimination and transferred readout (2026-12-27)

Source: exact `main` `1a055539cb67f38c68f983d349c4dc9464847e33`; only ledger files changed. Fresh real `Flat.__init__` / Coincidence SLL, public GPT-2 BPE/VSA assets with hashes in receipt, stock stochastic physiology, native auto routing, no production checkpoint. No external classifier: `LocalProjector` receives the actual event feature after each native teacher-forced prediction and fits only the original W, ridge=.1, frozen all other learning. Three actual active BPE IDs (red, blue, EOS); this is explicitly a minimal context/termination gate, not unrestricted 50,257-token generation or G3. Public `pure_neural_generate_response` runs independent greedy free rollouts without receiving targets, records literal output, committed selected IDs and actual finish reason. Teacher capture shares native fast prefill, role binding, query selection, initial SON reset and distribution; teacher-prefix EOS does not replay the free search SON update, so free evaluation is separately measured. Each prompt starts from restored state (`evaluation_context`, single-owner backup cache); initial/trained state SHA checked at stage boundaries, no mutation other than W fit. No tuning on evaluation prompts.

## Fixed paired panel

Original English scenes contain both colors, both assignments, both queries. Same scene but alternate question must change answer. Same two objects and same question but assignment swap must also change answer. Balanced labels; no lexical object/color shortcut; unique prompt token sequences, train vs wrapper vs entirely new object pairs. Pilot: 8 train/4 new wrapper/4 novel objects (16 prompts, 8 opposite-label scene pairs). Full panel option: 16 train, 8 wrapper, 8 novel. Fit only train; unseen prompts never enter `LocalProjector` statistics. No prior checkpoint, no vocabulary augmentation based on holdout. A 50% single-color result is chance in this deliberately balanced binary content task, even if exact response+EOS succeeds for half.

## 4×256 native mode pilot, seed 71

16/16 content and 16/16 teacher-EOS positions have real native final Mesh support; train support `[4 red, 4 blue, 8 EOS]`. Actual native fast query allocated two prefill ticks and one physical tick per content/EOS in this fixture (cfg=4 maximum, not four actual ticks per decoder step). Frozen W only fit 13/16 on observed train events. First native features identical before/after W update for all 16 prompts; initial and trained runtime digests restored exactly; teacher/free first-token agreement 16/16 in each arm. The complete raw records (vectors, physical tick frames, actual logits, raw free responses) are `cpu-4x256-native-pilot.jsonl.gz`. 

| Free-generation group | n | Before: first correct | After: first correct | After: exact content + EOS | After both questions correct / pairs |
|---|---:|---:|---:|---:|---:|
| Train | 8 | 4 | 5 | 5 | 2/4 |
| New wrapper | 4 | 2 | 2 | 2 | 0/2 |
| New objects | 4 | 2 | 2 | 2 | 0/2 |

Before fit **0/16 exact+EOS**. After fit **16/16 stop via learned EOS**, yet heldout always emits literal `red` then EOS (8/8), yielding 4/8 correct by balanced chance; neither heldout scene pair discriminated. This is native acquired termination, **not learned contextual relation**. Train 5/8 exact+EOS is in-sample, not generalization. Every row's emitted response and decision trace is retained.

### Why the failure is worth investigating

Same objects / same question, opposite assignment of red↔blue: native query cosine mean 0.999825 train, 0.999618 wrapper, 0.999153 novel. First actual event feature cosine ≈0.999872, 0.991006, 0.998836. After fitting W, predicted first token flips correctly for only 1/4 train assignment pairs; 0/2 wrapper and 0/2 novel. This is descriptive evidence of near-aliasing upstream of the readout, not proof of mathematical infeasibility or a causal exclusive explanation. Re-test on full geometry, then compare the existing default-off ordered preparation `consistent` at matched budget; no activation in main.

## Reproduction

Run from the exact source checkout; install project dependencies. Use same public asset pair from [baseline](../baseline/README.md). Linux guard at `../baseline/linux_guard.py`, Windows official `tools/limited_run.py`. Set `PYTHONPATH` to pinned source; `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Script `native_bpe_context_transfer.py --assets <disposable-root> --zones 4 --width 256 --seed 71 --panel pilot --query-mode native`. `analyze_receipts.py <receipt.jsonl.gz>` computes paired contrast metrics without fitting/tuning.

## Matched full-size 16×1024 native mode, seed 71

Same pilot panel and initialization, public BPE, 3 actual output IDs, no force-route/stimulus. Guard peak process RSS 2561.1 MiB. Train native support 4 red, 4 blue, 6 EOS (14/16 planned observations); 12/14 correct on fit events. All 16 first contents had genuine events; only 10/16 teacher EOS positions had genuine events, and all 10 were correctly scored after fit. Teacher/free first choice agrees 16/16 both before and after. Exact source before/after state digests verified.

| Free-generation group | n | Before: first correct | After: first correct | After: exact content + EOS | After both questions exact+EOS / pairs |
|---|---:|---:|---:|---:|---:|
| Train | 8 | 3 | 6 | 5 | 2/4 |
| New wrapper | 4 | 2 | 2 | 0 | 0/2 |
| New objects | 4 | 2 | 2 | 1 | 0/2 |

Before fit 0/16 exact+EOS. After fit 6/16 exact+EOS; 8/16 stop via learned EOS and 8/16 stop due to `no_mesh_event`. All first decisions jointly eventful; content correct 10/16 overall (6/8 train, 4/8 heldout = chance). The 4/4 wrapper free answers terminate due to no Mesh event, not learned EOS. The 16×1024 physiology manifests a stop opportunity bottleneck not seen in the 4×256 pilot. More scale did not establish context transfer. Raw receipt `cpu-16x1024-native-pilot.jsonl.gz`.

### Exact feature collisions, not merely close cosine

Same opposed scene assignments at both geometries produce **two exact opposing-label first-feature collisions in the 8 training cases**: `train-0-0-0` vs `train-0-1-0`, and `train-0-0-1` vs `train-0-1-1`. The complete observed 516-dimensional arrays are equal element-for-element within each pair, verified independently of matching SHA-256. Two mutually conflicting pairs limit *any deterministic decoder of these observed feature vectors* to at most 6/8 content decisions on this particular train panel/anchor, even an arbitrarily nonlinear decoder. In the full geometry the fitted native W reaches that ceiling (6/8). This does **not** establish a universal architectural bound for different contexts/states or recurrent trajectories. It makes increasing W capacity or changing regularization alone insufficient for these exact observations. Both shapes have 16/16 unchanged first-feature SHA when W alone fits; The complete native decoder-query vectors of those same two pairs are also exactly equal, although the mean cosine across all four opposing assignment pairs is just below one. This localizes these exact collisions to at or before query preparation, not deeper cortical scale or W.

Assignment-swap mean cosine full geometry query 0.999825/0.999618/0.999153 (train/wrapper/novel), corresponding physical first feature 0.999861/0.999596/0.998818. All heldout assignment pairs fail to both select the correct opposing colors. `contrast-analysis-native-paired.json` includes all pair measurements and exact collision-derived feature-only ceilings.

## Targeted full-size collision localization (train cases only)

`native_collision_localize.py`, 40 actual first-position native rollouts (8 train prompts × 5 arms), one fresh 16×1024 organism, frozen W and exact restored anchor. No W fit or heldout use. The two conflict pairs are real stock query/presented-input/raster/feature collisions. Initial full-prompt temporal input **is distinct** (first collision pair normal transmitted raw q max delta 0.01262), but final chosen decoder query has already collapsed. Copying analog input over the native return **only** at actual `compute_stimulus_vec64` calls, only at post-context `_language_token_components`, or both, does **not** resolve either collision. Original TTFS call still runs for identical telemetry; these are local diagnostic return substitutions, not changes to production code. This rules those temporal round trips out as necessary cause of the two exact collisions in this fixture. Actual stock route, four assignment pairs all eventful, matching after all controls.

| Train-only arm | Joint event pairs | Exact final query collisions | Exact first feature collisions |
|---|---:|---:|---:|
| stock | 4/4 | 2 | 2 |
| sensory temporal bypass | 4/4 | 2 | 2 |
| mesh temporal bypass | 4/4 | 2 | 2 |
| both bypasses | 4/4 | 2 | 2 |
| existing `consistent` ordered preparation | 4/4 | 0 | 0 |

`consistent` is an existing default-off prompt-only ordered residual, not our fabricated decoder. For the two former collisions, query L2 distances 0.38908/0.37260 and actual first-feature L2 distances 0.86155/0.91859. Removing exact collisions is necessary to separate those targets, **not sufficient for free language or context generalization**. All raw calls, frame hashes and exact restore result in `cpu-16x1024-collision-localization.jsonl.gz`, aggregate in `collision-localization-summary.json`. No codec change recommended from this result.

## Exact root cause: short content words removed in fresh-CA3 fallback

In pinned source [`ziwago/organism/flat.py`, `compute_clause_attractor_poles`](https://github.com/GitMaxer/lane1beta/blob/1a055539cb67f38c68f983d349c4dc9464847e33/ziwago/organism/flat.py#L5523-L5531), if no CA3 pole is admitted, the fallback selects token IDs using **decoded token length ≥4** and `CONTENT_STOP`. In our actual opposed scene prompts ("The lantern is red and the cup is blue. Which color is the lantern?" vs swapped assignment), short content terms `red` and `cup` vanish. The fallback actual input IDs decode identically in both prompts: `[lantern, blue, Which, color, lantern]`. In the cup query pair they likewise reduce to `[lantern, blue, Which, color]`. The full initial prompt representation differs; the selected fallback input sequence no longer carries the necessary distinction. This is a true upstream information-loss collision, not GPU behavior, TTFS precision, insufficient W capacity, or learned CA3 attraction in this fresh fixture.

Causal targeted test (`native_clause_filter_probe.py`): three transient bound copies of the actual native method, exactly one predicate changed from ≥4 to ≥3 or ≥1, unchanged compiled sham; stock physics and W, train-only eight real prompts, 24 actual first-position rollouts, full 16×1024, each restored; exact owner/W unchanged. Trace actual `compute_stimulus_vec64` IDs and actual post-Mesh features. Both originally colliding pairs now preserve `[lantern, red, cup, blue, Which, color, lantern]` vs `[lantern, blue, cup, red, Which, color, lantern]` (example) and generate distinct query and physical first SLL features.

| Exact fallback predicate | Joint-event assignment pairs | identical fallback-ID pairs | identical native query pairs | identical physical feature pairs |
|---|---:|---:|---:|---:|
| `>=4` sham | 4/4 | 2 | 2 | 2 |
| `>=3` | 4/4 | 0 | 0 | 0 |
| `>=1` | 4/4 | 0 | 0 | 0 |

Raw actual token traces, frame hashes and matched rollback in `cpu-16x1024-clause-filter-causal.jsonl.gz` and `clause-filter-causal-summary.json`. Do not simply make the floor global default: small atoms, negation, numbers, names, short non-English BPE pieces, unwanted noise and trained CA3 admission are other necessary tests. This is causal on fresh fallback only. It points to the need for a loss-audited contextual input contract before training at larger scale. The existing ordered preparation mode is a separate, label-free way of preserving differences, subject to independent actual free-generation tests. We did not change `main` or source code in the ledger branch.
