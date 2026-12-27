# Historical pretrace chronology — current-main native witness

**Read-only, detached research. No change to native source, trainer, credit
law, existing receipt schema or default physical path.** This independently
requalifies the Night Lab R10 witness against main
`a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`. Original research:
[round-10-synaptic-chronology](https://github.com/GitMaxer/lane1beta/blob/8809b9ea66d9601f4aa24e4d4ddb4cce029929a5/docs/research/night-lab-20261227/round-10-synaptic-chronology.md).
Actual clean probe checkout
`496a545e63bf7bfa157cd5f83df1892e3653990d`, runtime-source SHA256
`2277ab9a822342ce636b118daf9bfd311f48192889927aaf578c8db30a08d4dc`
and probe SHA256
`903304c265ebdde6a9a4cc40861fc0b6a845b4d22c77bc2cd54f4643fbdca183`.

## Concern and strict experimental boundary

Existing Wave35 historical dendritic/SST evidence and physical FF/FB/REC
receipts retain exposure-time information. However the immediate
`GenesisSynapse.learn` coincidence at teaching time uses
`0.6 * historical_event_batch + 0.4 * current_z_pre`. Future activity can
amplify an earlier event's immediate coincidence. This is separate from
the deliberately delayed eligibility reservoir and signed phasic-DA
policy. The witness holds delivered DA at zero, other current local
state and teaching factors fixed, and compares actual eligibility
deltas plus local weight motion.

In a small actual 2×32 MoE, 8 FF afferents, real native physical
steps and controlled initial soma produce an observed zone-0 event at
tick 1. Capture its live FF pretrace after that exposure and exact
full nine-field historical ring record, including branch/SST evidence.
At tick 2 use either repeated existing feature (amplitude 1 or 3),
a new feature, or teach at tick 1 as a control. Compare two byte-identical
disposable Column clones from the same actual end-of-dwell source. The
first calls the unaltered native historical teaching method; the second
temporarily substitutes **only observed exposure-time FF z_pre**, restores
the clone's live trace in finally, and otherwise calls the same method.
An independent B=1 outer-product oracle uses actual error, exposure
post/gates, current BCM and ACh, existing mask and applicable pretrace
to verify both eligibility changes. Source owner, its clocks and
Python/NumPy/Torch process RNG are exact before and after each compare,
including exceptional guard exit.

The process-local capture pins the exact data payload separately from
its public sub-digests and binds owner, column and synapse object
identity; old/missing/duplicate tick, whole-slot mutation, changed live
same-tick pretrace, foreign owner, wrong geometry, nonzero DA, frozen
warmup and tampered/rehashed payload fail closed. It is not a trusted
artifact signature, nor G3 or exportable runtime evidence. Equal-byte
outside copies cannot independently authenticate the physical origin
of a frame. No historical pretrace is reconstructed from later state.

## Measured replication

Two seeds (123,314) × sparse/default PDSR or supported dense × four
cases = **16 actual witness schedules**. All exposure windows have 32
native spikes and Mesh final-source zone-0 counts 29 or 20. Both arms'
32 independent oracle max errors are exactly **0.0**. Final source SHA
matches initial in all 16 cases; same-tick controls 4/4 cloned entire
states exactly equal.

| Observation | Actual historical credit | Exposure-pretrace control |
|---|---:|---:|
| Seed123 repeated unit, feature 0 eligibility L1 | 8.29191971 | 6.00649691 |
| Seed314 repeated unit, feature 0 eligibility L1 | 8.29086781 | 6.00573444 |
| Seed123 finite high repeat, feature 0 | 13.09712029 | 6.00649691 |
| Seed314 finite high repeat, feature 0 | 13.09545803 | 6.00573444 |
| Seed123 dense novel feature 1 | 2.40259910 | 0 |
| Seed314 dense novel feature 1 | 2.40229416 | 0 |
| Default PDSR novel feature 1, both seeds | 0 | 0 |

Repeated unit input later amplifies earlier immediate eligibility by
**38.05%** in all four seed/dispatch comparisons. Higher repeat gives
2.18049×; actual exposure pretrace is 1.0, later repeated pretrace
1.95122945 or 3.95122957 respectively. The default PDSR historical
source gate prevents future-only feature credit, but existing feature
trace still drifts (novel input case actual feature 0 eligibility
5.8893 vs 6.0065 in seed123). Measured local weight motion differs too:
seed123 repeated feature0 delta L1 .0028559004 versus .0020687834; dense
novel feature1 .0009436784 versus .0001201223. The latter is not zero
in the control, so don't confuse isolated immediate eligibility with
all weight effects.

In ten separate paired ordinary Integrated schedules (seeds11/314 ×
2×32, 3×64, 4×32, 5×64, 8×32), observer absent versus enabled,
training active transition and sleep request included, 12 ticks/arm
each. **240 actual physical ticks; 120/120 complete native output and
runtime state digest pairs identical.** Both arms' raw state/output
hashes retained in the evidence. No claim of G3, GPU, global training
improvement or a tested biological learning law.

## Validation and reproduce

45 selected CPU tests passed (22 new focused tests, existing Wave35
historical credit and Night Lab native credit-owner tests). Final
combined gate 4.53s pytest, 5.72s watchdog and 300.3MiB peak RSS. The
16-witness/10-configuration final evidence run 11.15s watchdog,
282.5MiB peak RSS, one thread; both below 1.2GiB and five minutes.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/native_pretrace_chronology.py --parity --output /tmp/pretrace.json
python -m pytest -q tests/test_native_pretrace_chronology.py \
  tests/test_wave35_historical_dendritic_credit.py \
  tests/test_nightlab_10_credit_frame_owner.py
python reports/research/native_pretrace_chronology/verify_receipts.py
```

Raw JSON SHA256
`ba246c6a853d925d0b80f600f2e97aba94896e8fe5db19f4bb828b0344d63092`;
lossless gzip SHA256
`f7ece062fbfab8aa32b65b0982f6df4d2f1f75aae39b3d619820aaa248a83565`.
The verifier independently recomputes ratios and checks both ordinary
parity arms and the source integrity declarations.

## Recommended next research gate

Do not change existing native policy now. A proposed strict diagnostic
versioned receipt might record actual FF/FB/REC pretraces after their
owning physical clock, bind exact owner and tick, and abstain if
missing rather than infer earlier states from later FP32 traces.
A candidate exposure-time override must be confined to immediate
historical supervised coincidence, preserve delayed DA and normal
current-tick policy, measure owner memory/timing, and pass native
heldout learning, real free generation, retention and exact rollback
before any decision to introduce it. Explicitly decide whether historical
immediate credit should use exposure-time or delivery-time context
before adopting a new learning law.
