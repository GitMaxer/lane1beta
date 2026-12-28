# Frontier 02.3 — native last-writer integration pilot

Status: first native execution complete; see measured result below. The initial detached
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

## Actual completed run (GitHub Actions 52360076901)

[Workflow execution](https://github.com/GitMaxer/lane1beta/actions/runs/52360076901),
[raw artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52360076901/artifacts/18077901449).
Head `82160f92fef350abbe2792cf57c8e91e56fdf919`; runtime SHA
`6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99`.
Both verified public tokenizer assets, reviewed source qualification,
three Torch footprint tests, and both CPU execution steps succeeded.
The workflow is green because a prespecified scientific abstention
is recorded as a valid experiment outcome, **not** because retention passed.

**Controlled real native physical fixture (32 IDs):** actual 2 training
pairs produced 4/4 scored Mesh and dendritic writes. The next actual
two-role wave had both scored physical credits, 8 physical ticks;
the EOS writer's realized 1,344 coordinates occupied 2 disjoint basal
blocks, stock norm 0.0098104656. Both native old roles rank 1 with
physical events. From the same-wave zero-writer control, local STOP
loss 1.01265454 -> 0.94758731, gain 0.06506723. Worst observed old
normalized drift 0.56431174 (below 1). Seven actual native probe
readbacks (including both zero controls) restored the complete origin;
an independent accepted trial matched the stock trial, max norm
0.0098104656. **The algorithm accepted the unmodified stock proposal**,
alignment 1, not a superior corrective update. Complete terminal
fixture owner exactly restored. 454.8 MiB peak RSS, 11.61 s.
No claim of true language retention from a controlled fixture.

**Fresh 4x256 full native owner:** actual 50,257 GPT-2 BPE vocabulary,
seed 1885; initial A exact with EOS 0/8, after 36 supervised pairs
across three 120-tick waves **A 8/8, heldout 4/4 newly exact**, all
eight first native events available. 360 train ticks, 69 actual Mesh
updates (24/22/23), 72 dendritic writer updates. All eight repeated
raw free rows exactly identical from the same owner. 24 observed
free rollouts, 176 total free ticks; actual outputs initial and final
are preserved in the raw JSONL. The first fixed old train case
A-train-0-black provided two actual eventful teacher readbacks.

The single stock B event then produced the prespecified **new STOP
credit unavailable** refusal. No full-owner trust-region trial or
B endpoint efficacy was measured; no silent substitute or relabeling.
A narrow instrument limitation: the original STOP gate emitted its
raw B writer receipts only after qualification, so the detailed
failed credit receipt is not available in this first run. Full
pre-B exported owner restored exactly at
`5f36e1038f91c57f24833cb337357f8a11988aa8bebbfd69feec2e5010a820a7`.
977.3 MiB peak RSS, 119.78 s. This is a genuine newly acquired native
A state, but it does not demonstrate guard efficacy on new B training.

[Raw FRONTIER023 records from the Actions log](native-run-52360076901.jsonl)
are preserved without reformatting their JSON payloads; the run artifact
contains the original command streams including guard logs.

## Separate prospective CONTINUE diagnostic (after the STOP refusal)

Do not replace or reinterpret the completed STOP result. A new
fixed diagnostic uses the same seed, panel, exact assets, curriculum,
A gate and prior tolerances, no reseed. On qualification, capture the
first B native writer at its immediate exit (full exported state),
finish the single stock wave solely to bind actual physical role
receipts, and always log **both** even if qualification refuses.
Restore the actual mid-batch owner exactly before candidate tests,
rather than pretending subtraction across the later EOS writer is
a real state. Measure two predeclared arms: fixed pre-B old anchor;
and same-mid-writer zero-step anchor strictly for local mechanism
validation, never pre-B retention. No completed-wave B efficacy,
no inference changes and no production commit. Full terminal pre-B
restore required. Run in separate workflow
`.github/workflows/frontier02-native-content.yml`.

## Actual completed CONTINUE diagnostic (GitHub Actions 52361651728)

[Workflow execution](https://github.com/GitMaxer/lane1beta/actions/runs/52361651728);
[original raw artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52361651728/artifacts/18077349571).
The 52 raw JSON records are retained in the Actions execution and artifact;
the separate full-vector JSONL mirror is not committed (publication
review blocked the additional raw-state copy).
Head `35fb08903ffda76063eb23eb387467d32a120f62`; same runtime SHA as
the completed STOP run. All three native Torch contracts, both public
tokenizer hashes, source qualification and the real full-vocab run
passed. 1174.9 MiB peak RSS, 292.43 s, exit 0.
The experiment reproduced the 36 A training pairs, 360 ticks,
69 Mesh updates and 72 dendritic writes. Initial free A was 0/8,
after-A A 8/8 including all four newly exact heldouts; eight repeated
same-owner raw A rows were identical. The heldouts were not used by
the guard, but this remains one seed and the same panel, not independent
generalization evidence.

The B-train-0-purple stock wave used ten physical ticks and emitted both
roles. CONTINUE target ID 14032, prefix empty, native Mesh event
available, scored native Mesh loss 11.85318565 (predicted ID 2330);
STOP target ID 50256, prefix [14032], **eventless**, no scored loss.
This independently reproduces the reason for the earlier STOP
abstention, without manufacturing an EOS credit. The saved actual
mid-content-writer full owner was restored exactly with
`training_active=True`; realized content writer and bank updates each 1.
The proposed footprint had 841 FP32 coordinates in four disjoint
orthonormal directions (32 and 681 w_dend_out coordinates, 32 and 96
w_core_dend_out coordinates); stock norm 0.0007868589463. Exact stock
image reconstruction and complete trial restoration were verified.

| Prospective arm | Zero old ratio | Stock old ratio | Outcome |
|---|---:|---:|---|
| Fixed pre-B A anchor | 8.791290604 | 8.791290604 | anchor_already_violated; zero update |
| Same mid-writer zero control | 0 | 0.002403259 | accepted unchanged stock; independently repeated |

Real local content loss 12.0581550598 -> 12.0455341339
(gain 0.0126209259), stock alignment 1.0, local nonlinear linearization
error ratio 0.00163800136. Twelve actual solver readbacks (1 and 11),
plus exact independent accepted repeat and the separately recorded
zero/stock controls. Each reported exact full exported trial restore.
The accepted value uses the captured four active dendritic readout
tokens and native auxiliary logits; it is **not** a new 50,257-ID
Mesh loss or a completed-wave generation result. No superiority
over stock was observed.

The 8.79129 ratio is driven by old STOP Mesh L2 drift 0.87912906
against fixed 0.10 budget; it is identical with the current
readout write zeroed and with stock. Old CONTINUE Mesh L2 drift
0.84440895 is also identical. Old CONTINUE margin changes from
2.00591660 to 1.54099274; old STOP margin changes from 3.13003540 to
3.36755943; both old role ranks remain 1. Thus the severe representation
drift is not caused by the isolated write and does not by itself prove
behavioral forgetting. The zero control retains all other mid-B
side effects, including the native bank update; it does not locate a
specific causal upstream component. A guard over this narrow
footprint alone cannot repair an already-violated anchor under the
current admission contract.

The terminal complete pre-B owner was restored exactly at
`ab400facb224c907892e8dcf60c00cae33ef3ccd61b601b85d69d2e0e45a3fe4`.
This establishes a full-vocabulary physical train-only measurement
seam and correct fail-closed behavior, **not** full-wave learning,
native continual-learning retention, or improved generalization.
The next preregistered step should isolate the causal change across
native pre-event/context/bank/readout/mesh transitions before widening
the protected footprint; qualify eventful STOP independently, then
perform matched full B waves with an independent free-output panel
and cost accounting. No runtime files or master state changed.

