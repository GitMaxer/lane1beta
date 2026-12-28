# Frontier 02.5 — Evidence-Gated Vocabulary Expansion

Stacked on completed Frontier 02.4 report commit `869e86f0f1c92991cc50221df538b4eb9927d61d`.
No changes to native runtime, qualification record, inference output
vocabulary, archive laboratory or master checkpoint. This is a research-only
scoped contextual intervention, not a deployed learning rule.

## Observed motivation and falsifiable hypothesis

The completed fresh full-vocabulary 02.4 run
[52379218126](https://github.com/GitMaxer/lane1beta/actions/runs/52379218126)
found the first old-budget crossing at `registered_before_reward`:
ratio 4.697222503 at tick 360, before any new physical tick. With the
same pre-B evaluation flags, old STOP readout L2 was 0.4697222503
against a 0.10 budget. Reward exit was identical; terminal stock ratio
8.791285540, A 7/8, B 0/8. Hippocampus off and recovery +1 also failed;
the latter recovered zero physical training tokens. All owners restored.

Source mechanism: native `_ensure_token_col` appends a write address
and provides zero-filled capacity; no learned column is needed for it
to enter `ro.col_to_tok`. Native TDR ranks that list, and native
readout/apical context uses a normalized softmax of candidate scores.
A new zero-evidence slot therefore *can* change the readout and TDR
cue before physical learning. The 02.4 interval also contains counters
and mode changes; registration-alone sufficiency is not inferred from
chronology and must be tested.

## New mechanism

- An immutable append-only address ledger distinguishes **allocated**
  write-bank columns from **context-eligible** addresses. Existing
  source addresses are grandfathered (not retrospectively proven).
  New allocations remain pending by default; same ordering and owner
  identity enforced. No prompt, intended answer, heldout or target is
  used as a context-time whitelist.
- Research `ContextView`: for TDR, pass the admitted address view
  to the original native index **before** ranking. Flat remaps selected
  token IDs into the real allocated columns; never substitute proxy
  scores. Also filter pending IDs from tensor-based basal/apical cue
  integration with the original native cue arithmetic. Native episodic
  mapping votes remain untouched. This is a context-route intervention,
  not a mask on Mesh outputs: all 50,257 Mesh target IDs remain available
  throughout training, teacher reads and free generation.
- The whole native update still allocates and writes the new target.
  Actual physical training credit, target-column before/after realized
  change, new local/teacher loss are not conflated. The release
  contract requires both physical CONTINUE/STOP roles, verified target
  writer, full output vocabulary, exact same terminal owner for the
  release readback, both quarantined and released endpoint admission
  (fixed old budget <= 1, each new role non-regressing, gain >= 1e-6).
  No candidate is installed; an endpoint gate cannot certify
  unmeasured intermediate transitions. A failed gate does not rewrite
  or synthesize physical credit.

## Predeclared protocol (no measurements claimed before run)

- Exact reviewed runtime source hash, same Flat 4x256, seed 1885, public
  GPT-2 BPE hash pair, 50,257 ordered Mesh IDs, three waves x 12 A
  training pairs, same lexical A/B panel as 02.4. Require A 8/8,
  newly exact lexical holdout, identical raw same-owner A free repeat
  and exact fixed old train observation. No reseeding or retuning.
- Fixed old training case A-train-0-black, both roles, same 264
  constraints/tolerances as 02.3/02.4. B case B-train-0-purple.
  Original pre-B inference flags used for every teacher measurement.
- Four same-origin zero-physical-tick controls, exact rollback after
  each: counters only (native counter increments from the wave source);
  actual native registry allocation only (both target and already
  present EOS, and full Mesh ensure); allocation + readout cue
  filtering only; allocation + joint TDR/readout contextual view.
  Check original three old readout matrices and full Mesh projector
  unchanged, new address has zero weights across the three matrices,
  physical tick/counters unchanged in allocation arms. Evaluate the
  same old train observation. Report raw decoded free results for all
  eight A cases in stock and joint registration arms, not used in gate.
  Readout-only comparison is a route-control, not an isolated TDR
  effect: TDR also chooses the readout shortlist.
- Two actual one-pair B waves from same qualified pre-B owner: stock,
  and joint quarantine applied throughout the native training call.
  Verify real target-column mutation per actual writer. Measure
  native full-vocabulary old/new teacher and 16 free A/B cases.
  Then remove the contextual filter and evaluate that **same** joint
  terminal owner (no data writes) as a release counterfactual. Evaluate
  quarantine and release admissions; never commit either. All waves
  and zero-tick controls restore exact pre-B exported owner. Report
  physical work, update counts, actual role credit including eventless,
  output failures and full free outputs; matched training pair count
  does not imply matched physical compute.
- One old train anchor, one fresh native seed, one B pair. The A lexical
  heldouts are previously used research panel; no independently
  selected generalization or B120/240/360 retention claims. The experiment
  separates address interference from later physical/credit drift; it
  does not repair other native mechanisms if their budgets still fail.

## Execution

```sh
PYTHONPATH=. python -m unittest discover -s tests -p test_frontier_address_admission.py
PYTHONPATH=tests:. python -m tools.probes.frontier_address_native --fixture
python -m tools.probes.frontier_address_native --assets /disposable/assets
```

Dedicated `.github/workflows/frontier025-native.yml`: source and public
tokenizer hashes, previous and new contracts, real 32-ID fixture (only a
physical seam), then fresh full-vocabulary research run. Sequential
CPU-only bounded runner (3.5 GiB RSS, 180/900 s wall bounds). The
repository Windows limited-run contract remains unchanged. Aggregate
metrics and synthetic research panel decoded outputs only, no raw state
vectors/checkpoints in Git or artifacts.

## Promotion boundary

If joint view prevents the zero-tick crossing, that demonstrates
incremental context eligibility, not full continual-learning stability.
Only if physical credit and both endpoint gates pass may a release be
labeled a research candidate; it is not installed. Independent multi-seed,
full-wave old/new free retention and causal-path qualification remain
necessary before a production proposal.

## Controlled fixture setup correction

First workflow [52384000913](https://github.com/GitMaxer/lane1beta/actions/runs/52384000913)
passed source/asset and contract tests but correctly refused the 32-ID
seam before the full run: standard `owner()` eagerly registers every
readout address, leaving no novel allocation. The preliminary run did
not produce a full-vocabulary result. Construct the same physical
fixture and stand-in codec with a predeclared single omitted readout
address (ID 30) **before** any A training; Mesh still holds all 32 IDs.
No full-run seed, panel, anchor, thresholds or target changed.


## Completed native evidence

[Run 52384444378](https://github.com/GitMaxer/lane1beta/actions/runs/52384444378)
([aggregate evidence artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52384444378/artifacts/18086079330))
completed at source commit `51e3b51d141ba7de242596d06ca0a119d4badf37`. All 46 contracts (14 subtests)
and the corrected native seam passed. Seam stock/joint ratios 5.183884/0;
full run 458.34 s, peak 1003.6 MiB, seed 1885, A acquisition 8/8 with
all four heldouts newly exact. All four zero-tick arms and two actual B
waves completed with exact origin restoration.

| Zero-tick control | Fixed-anchor ratio | Violations | Free A |
|---|---:|---:|---:|
| Counter only | 0 | 0 | not measured |
| Native registration | 4.697223 | 145 | 8/8 |
| Registration + readout cue filter | 3.927005 | 72 | not measured |
| Registration + both cue/TDR filters | 0 | 0 | 8/8 |

Registration alone was sufficient to cause the fixed-anchor breach:
three existing readout matrices and the full Mesh projector unchanged,
new column zero, clock unchanged; counters alone did not reproduce it.
Joint context admission eliminated the measured zero-tick drift.

| Physical one-pair endpoint | Old ratio | A | B | Physical credit CONTINUE/STOP |
|---|---:|---:|---:|---|
| Stock | 8.791286 | 7/8 | 0/8 | yes/no |
| Joint quarantined | unavailable (old CONTINUE eventless) | 7/8 | 0/8 | yes/no |
| Joint released, same terminal owner | 5.359487 | 7/8 | 0/8 | yes/no |

Both actual training waves used 10 physical ticks, one SLL update, two
dendritic updates, one hippocampal episode, and a real target writer
(64 nonzero target entries). Neither candidate had complete physical
credit; all new CONTINUE teacher reads were eventless. All three
endpoint admissions rejected, address release stayed quarantined, no
candidate installed. An unavailable old measurement is not a reduction
in drift. Zero-tick success does not establish physical consolidation.
Next: bounded native learning-gain adaptation under the same address
quarantine and immutable old/new role gates (Frontier 02.6).
