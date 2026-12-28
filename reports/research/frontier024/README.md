# Frontier 02.4 — Causal Stability Engine (research)

Stacked on Frontier 02.3, commit `264dadfb058cdb5a4596fd124fcabb2e225dc8ce`.
This is a train-only detached diagnostic and candidate gate, not a change to
the Flat learning rule, inference, source qualification, or master checkpoint.

## Motivation and hypotheses

The completed 02.3 CONTINUE run (52361651728) found a fixed pre-B old STOP
Mesh L2 drift of 0.87912906 with the isolated dendritic matrix writer both
zeroed and stock, against budget 0.10. Old ranks stayed 1. Its stock content
writer was locally admissible, but that cannot repair the already-violated
upstream anchor. The B STOP receipt was eventless. This does **not** locate
a causal module or prove behavioral forgetting.

Prior to a new run, fix these hypotheses and arms:

1. Mode confound: `language_full_window` / `training_active` differ between
   mid-training and pre-B evaluation. Measure both switched on, without
   training, at the exact pre-B owner. All actual cut comparisons use the
   original pre-B inference flags, restored again after every read. The
   mode-only control is intentionally not an admissible cut.
2. First observed normalized budget crossing in the actual native stock
   wave precedes the final dendritic writer. If not, report the measured
   ordering instead. A crossed interval can contain coupled physical
   transitions; do not infer a single causal writer from chronology alone.
3. Two prospective same-origin controls: native spiking+dendritic scope
   without hippocampal learning, and full native scope with one additional
   bounded physical recovery window. These change whole trajectories;
   compare actual ticks, update counts, physical role receipts and endpoints.
   Do not treat either as matched-compute or isolated single-weight ablation.

## Predeclared fresh native protocol

- Seed 1885, real Flat 4x256, CPU, complete ordered 50,257 GPT-2 BPE IDs,
  actual public tokenizer assets verified against the historical hashes,
  and exact reviewed runtime source hash unchanged from 02.3.
- Same fixed lexical panel and stock A schedule: 3 x 12 pairs, 360 ticks
  expected. Require A 8/8 content+EOS, at least one newly exact heldout,
  identical repeated raw A panel and identical old train reference.
  Failed A/source/repeat qualification stops B; no reseed.
- One actual B train case B-train-0-purple, no heldout gate. One old train
  case A-train-0-black, old CONTINUE and STOP, 264 fixed constraints:
  readout/TDR 64 coordinates each (0.025), their L2 drifts (0.10), Mesh
  read L2 (0.10), and full-vocab target margin (0.10), per role. No rebase.
  This is a deliberately bounded localization pilot, not the full
  independent retention panel.
- Twenty-three stock cuts, including pre-B, before/after reward, query
  exit, for each token: context ready -> physical window -> pre-learn
  consumed prediction -> SLL learning -> credit exit, readout batch
  entry, each writer's basal-update/bank entry -> bank exit -> writer
  exit, then batch and completed wave exit. The cut before bank includes
  prior regulator operations; no claim it is an isolated basal writer.
- Only native quiescent states can be saved. A pending single-use Mesh
  prediction receipt is **never** serializable or bypassed. Capture while
  the stock wave runs, without any evaluation or restore inside it. Each
  snapshot gets a private disk before-image, checked against exported
  digest and exact owner after restoration. Read cuts only once stock
  wave is finished. No fabricated numbers for eventless reads, no silent
  dropping of unavailable cuts. A gap prevents precise bracketing.
- Per arm measure genuine physical training receipts for both roles,
  old teacher drift, new full-vocab teacher NLL, free actual A/B outputs
  (all 16 cases, reported but not admission), exact rollback. Any missing
  new role or eventless training receipt fails admission. Require old
  ratio <= 1, each new role non-regressing, and total new teacher gain
  >= 1e-6 from same fixed pre-B state. The guard labels a research
  candidate but **never installs it**. Each trial restores pre-B exactly.
- The A panel is only four train and four lexical holdouts, repeated
  in prior development. This is not independent generalization evidence.
  B training is one observed pair per arm; not B120/240/360 or multi-seed.

## Architecture

`frontier_causal_stability.py`: immutable bounded measurements,
identity/budget/scope checks, chronology and missing-cut contracts,
first observed violation, reject-only physical-credit admission, exact
transaction rollback/fail-closed exception. No torch or Flat dependency.

`frontier_causal_native.py`: source-verified actual Flat adapter,
native method-boundary capture, private temporary state disk (max 8 GiB,
24 snapshots), consistent read flags, native physical trace parity,
stock, official scope and recovery comparisons; aggregate outputs only
(no state vectors/checkpoints in Git or artifacts). A small controlled
32-ID fixture first exercises actual checkpoint seams; not retention.

Run sequence on isolated Linux Actions CPU runner (single BLAS/Torch
thread, 3.5 GiB RSS guard, 300 / 1200 second bounds, sequential heavy
steps) or the repository-prescribed Windows limited runner:
```sh
PYTHONPATH=tests:. python -m pytest -q tests/test_frontier_causal_stability.py tests/test_frontier_native_readout_trial.py
PYTHONPATH=tests:. python -m tools.probes.frontier_causal_native --fixture
python -m tools.probes.frontier_causal_native --assets /disposable/assets
```

The qualification workflow is `.github/workflows/frontier024-native.yml`.
No measurements are claimed before execution. A successful scientific
abstention is not an efficacy pass; invariant or infrastructure failure
hard-fails. No private raw intermediate snapshots are published.

## Promotion boundary

If a pre-writer violation survives mode normalization, the next gate must
protect a wider physical transition than the two dendritic matrices.
Use a separately pre-registered counterfactual at the measured interval,
with certified quiescence and frozen old anchors. Stop credit is not
repaired by relabeling missing events; recovery must be actual and its
physical cost measured. Only after independent matched full-wave A/B
and multi-seed tests should a coordinated update be proposed for runtime.

## Aggregate evidence auditor and current verification

`frontier_causal_audit.py` consumes the aggregate Actions log or local
`causal.log`, verifies declared cut order, clocks, denominator, first
observed crossing, old endpoint and teacher gain arithmetic, free-output
counts, rollback assertions, and distinguishes traced-path coverage from
an endpoint-only verdict. It cannot authenticate the native state without
the actual source run. Run:
```sh
PYTHONPATH=. python -m tools.probes.frontier_causal_audit /path/to/causal.log
PYTHONPATH=. python -m unittest discover -s tests -p 'test_frontier_causal_*.py'
```
The local standard-library suite passed 28/28 (21 engine and 7 audit).
A separate deterministic local stress check passed 5,000 randomized
traces and 10,000 admission combinations. These are logic contracts, not
native efficacy.

[First native qualification run 52379218126](https://github.com/GitMaxer/lane1beta/actions/runs/52379218126)
at `4e5791bf745e788c75aff72fcc2afa4ef2552716` passed source qualification,
public tokenizer SHA verification, 24 CPU contracts (21 engine + 3 prior
native footprint), and the controlled native fixture, including all 23
quiescent boundaries and exact terminal restoration. The 25-second
fixture step used a 32-ID stand-in codec. The full-vocabulary diagnostic completed later; results below.

## Completed qualification: Actions run 52379218126

[Original aggregate artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52379218126/artifacts/18086881038).
The full experiment finished successfully (874.33 s, peak 1261.3 MiB RSS).
It reproduced A 8/8, including four newly exact lexical heldouts, and
verified all 23/23 actual cuts with available eventful old reads.
Private snapshot total 4,190,993,267 bytes; none published. The separate
aggregate auditor verified the complete log and all three trial verdicts.
The 32-ID fixture had both physical credit roles and exact restore
(25.29 s, 464.2 MiB). This is not a full B schedule.

The flags-only control at fixed pre-B state produced ratio 3.658313605
(old STOP Mesh L2), so mode is a real confound. Under uniform pre-B
inference flags, the earliest stock crossing was **registered_before_reward**
at tick 360, the same tick as pre-B: ratio 4.697222503, 145 violated
constraints, driven by old STOP readout L2 0.4697222503. Old CONTINUE
readout/TDR/Mesh L2 were 0.202367497/0.369017605/0.224464104; STOP
0.469722250/0.286049718/0.463145809. Both old target ranks stayed 1.
Reward exit was identical; query exit 6.268167131, first physical exit
5.116234870, STOP physical exit 7.091333388, STOP credit exit 8.791285540;
every subsequent writer/bank cut and terminal stock had the same ratio
8.791285540. The first interval includes registration and bookkeeping,
not yet an isolated causal writer.

| Actual arm | Ticks | Old ratio | A exact | B exact | Physical credit | Admission |
|---|---:|---:|---:|---:|---|---|
| Stock | 10 | 8.791285540 | 7/8 | 0/8 | CONTINUE only | rejected |
| Hippocampus off | 10 | 8.921155930 | 7/8 | 0/8 | CONTINUE only | rejected |
| Recovery +1 | 14 | 11.257638931 | 7/8 | 0/8 | CONTINUE only | rejected |

All three restored the pre-B owner exactly, no candidate installed.
The same A-train-0-white free case emitted ` black<|endoftext|>` in
all three arms, rather than its expected color. Recovery +1 spent four
additional ticks but recovered zero physical training tokens; STOP
remained eventless. Its new teacher gain was 0.711693336 summed across
roles, but the STOP role regressed 0.167740988 -> 0.837970573, so this is
not an admissible gain. The two other arms had eventless new CONTINUE
teacher observations; missing loss is not zero. Scope-off and recovery
have endpoint-only coverage, not a fully traced path. One seed, single
B pair, known A panel: no independent generalized retention claim.

**Next direction:** isolate the zero-physical-tick registration interval.
In the pinned source, `_ensure_token_col` allocates zero-filled columns
and immediately extends the address registry; TDR ranks that registry
and readout context normalizes candidate scores, so an untrained address
can perturb the old context without a learned synaptic change. This is
a mechanistic hypothesis to test, not an already demonstrated
isolated cause. Frontier 02.5 should separate write allocation from
contextual eligibility while preserving the full Mesh vocabulary.
