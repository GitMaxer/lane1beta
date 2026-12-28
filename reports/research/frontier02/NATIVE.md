# Frontier 02.3 — native last-writer integration pilot

Status at implementation: native execution pending. The initial detached
Frontier 02 code and results are unchanged. This pilot adds no `ziwago/`
bytes, no production hooks or inference substitutions and never loads the
master checkpoint. Exact source qualification is prepared by the existing
reviewed Wave42 stepguard record; no new native source is qualified here.

## What is actually integrated

The adapter observes real `Flat.train_wave_with_neuromodulator_reward`
and the final actual `DendriticPlateauMatrixReadout._learn_readout_token`
writer of a singleton-content + EOS pair. It requires the corresponding
real STOP Mesh training receipt, a scored physical event, a realized
readout delta and exact post-wave matrix identity. Captured d_NMDA,
q_norm, auxiliary scores, active readout IDs and target are bound in a
receipt. The decision instrument from Frontier 02 uses at most four
orthonormal directions: basal/core, target-column/rest of the actual
nonzero delta. Padding and changes outside that footprint are forbidden;
the exact zero and stock images must be representable byte-for-byte.

Trials replace these two matrices on the **disposable post-stock-wave**
owner, keeping the stock bank, CA3, Mesh, chemistry, regulator, trace and
other wave side effects fixed. This is a last-writer replacement
experiment, not a closed-loop training or side-effect rollback policy.
The zero control removes only that final matrix delta. The stock control
reconstructs the complete realized stock matrix update. No live owner is
left changed by the experiment.

Each candidate reads the old TRAIN case afresh through the actual native
teacher route, both CONTINUE and STOP, including physical event frames,
all 64 Readout and all 64 TDR context coordinates, both complete cue
norm drifts, full Mesh-read L2 drift, and full ordered vocabulary target
margin. This is 264 scalar constraints across two roles (coordinate
tolerance .025, complete cue and read L2 tolerance .10, margin .10).
The actor is still Mesh, not the dendritic/TDR candidate set. Raw
unmodified Readout/TDR vectors, actual frames, readout hashes, rank and
margin are logged; eventless reads do not pass. New local loss uses the
exact native regulator objective with actual captured d_NMDA and
auxiliary scores over active readout columns, not a claim about free
full-vocabulary Mesh loss.

Each trial uses the actual FP tensor image, validates the realized norm,
runs native evaluation transactions and checks complete exported owner
digest before and afterward (includes RNG and physical state; excludes
unexported caches according to native export contract). A failed restore
is a hard error. Acceptance is repeated independently; no production
commit is made. The workflow retains raw logs including abstentions.

## Two separate modes

1. **Physical seam:** existing real small native CI owner, controlled
   cortex, stand-in 32-ID codec. Two actual native training pairs, then
   one same-family write. Reference is the post-wave zero-writer
   control, NOT a pre-B memory anchor. This tests footprint, genuine
   native readbacks and transaction mechanics strictly, not learning of
   real language or independent retention.
2. **Fresh actual Flat:** public verified GPT-2 BPE only, stock 4x256
   native constructor, seed 1885, full ordered 50,257 Mesh IDs, three
   waves of twelve balanced A training pairs (36 pairs total), full
   training-window and spiking/dendritic/hippocampus modules, unmodified
   native query mode. Use historical long-fragment panel but make no
   cross-source parity claim. Actual initial and final free A panels use
   native single-beam generation, recovery=1, release adaptation on,
   max_tokens=3. Require A 8/8 exact content+learned EOS, at least one
   newly exact lexical heldout, and identical repeated raw A panel from
   same owner before any B event. Failed A -> no B, explicit abstention.
   Only first predeclared A TRAIN case enters anchor (bounded pilot);
   all remaining A and B heldouts stay out of gate. On qualified A,
   observe exactly one B train pair and its final STOP write; compare
   free A/B panel after stock versus accepted replacement, if any.
   Restore the entire pre-B owner exactly. This is explicitly **not**
   the full B120/240/360 continual-learning protocol. No reseed and no
   post-hoc relaxation.

The fixture and full runs are sequential on a separate CPU runner; the
Linux guard checks RSS (3.5 GiB) and wall time (180 / 720 seconds), with
one Torch/BLAS thread and no CUDA. Windows heavy-run requirements remain
unchanged. Public tokenizer files must match the two historical hashes
before constructing real full Flat. If assets cannot be obtained, the
full test is not executed and the failure stays visible.

Run:
```sh
PYTHONPATH=tests:. python -m pytest -q tests/test_frontier_native_readout_trial.py
PYTHONPATH=tests:. python -m tools.probes.frontier_native_readout_trial --fixture
python -m tools.probes.frontier_native_readout_trial --assets /path/to/disposable-gpt2-assets
```
Dedicated workflow: `.github/workflows/frontier02-native.yml`.
No evidence is asserted here before its actual run.
