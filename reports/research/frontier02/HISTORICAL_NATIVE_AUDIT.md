# Frontier 02.3 — observed native state audit (not an intervention)

Independent retrospective calculation on the actual native 1885 long-panel
source and cue receipts from ca3-fix, immutable commit
`957a2c3456c72c6abe417599009a95598287c3d1`.
Source [credit ledger](https://github.com/GitMaxer/lane1beta/blob/957a2c3456c72c6abe417599009a95598287c3d1/tools/probes/ca3_fix/results/hour-selective-memory/native-1885/1885-credit.jsonl.gz),
[summary](https://github.com/GitMaxer/lane1beta/blob/957a2c3456c72c6abe417599009a95598287c3d1/tools/probes/ca3_fix/results/hour-selective-memory/native-1885/native-factorial-summary.json)
and [manifest](https://github.com/GitMaxer/lane1beta/blob/957a2c3456c72c6abe417599009a95598287c3d1/tools/probes/ca3_fix/results/hour-selective-memory/native-1885/SHA256SUMS).
The downloaded compressed credit and raw summary bytes match their manifest
SHA-256 exactly. 1,679 actual records, 288 cue and 288 matching source
receipts. All 32 A pre-B repeated source contexts in four arms match
their original source values and event availability.

The current pilot's predeclared coordinate tolerance .025 and complete
cue L2 tolerance .10 are applied to the **actual recorded** 64-component
readout and TDR onset contexts. For each of eight old A cases at each
of B120, B240, B360 in each of four arms, compare to its own qualified
pre-B A360 receipt. Validate actual eventfulness and cue/source
qualification, join native free exact-EOS/margin evidence from
the checksum-pinned published summary by exact case ID. The pilot's
selected training case is A-train-0-black; heldouts are used only for
this retrospective audit, not for learning or parameter selection.

| Measurement | Result |
|---|---:|
| A onset cases violating partial cue budget | 96/96 |
| A TRAIN cases violating | 48/48 |
| A heldout cases violating | 48/48 |
| Predeclared selected TRAIN case violates | 12/12 arm/dose endpoints |
| Original free A exact-EOS lost, also violates | 34/34 |
| Original free A exact-EOS preserved, also violates | 62/62 |

At the final stock endpoint, mean per-case readout L2 drift .837
and TDR .447; even static projected dendritic arm .837 and .447.
The new guard detects these observed large changes, but is overly
restrictive as a standalone indicator of functional forgetting: every
correctly retained case also violates. Many source drifts can be
functionally harmless or reflect state changes outside the controlled
writer. This result is **not** evidence that the new algorithm prevents
loss, that tighter protection is optimal, that correction is feasible,
or that a single anchor generalizes. Do not use these heldout outcomes
to tune the tolerance. Future training-only calibration and
independent state/role-sensitive margin/transport tests are necessary.

The credit receipts contain onset context vectors, mixed pre-temporal cue
and the grounded first 64 Mesh feature values. An additional independently
checksum-verified [raw native ledger](https://github.com/GitMaxer/lane1beta/blob/957a2c3456c72c6abe417599009a95598287c3d1/tools/probes/ca3_fix/results/hour-selective-memory/native-1885/1885-native.jsonl.gz)
(524 records, 288 free rollouts) provides full 516-coordinate Mesh decoder
inputs, raw full-vocabulary margins and literal free outputs. All 32 A
pre-B raw repetitions match exactly. Every joined raw free decision
matches the published summary.

| Genuine role | Matched eventful | Full read L2 > .10 | Absolute margin drift > .10 |
|---|---:|---:|---:|
| CONTINUE | 96/96 | 96/96 | 62/96 |
| STOP, same exact surface prefix | 62/96 | 62/62 | 36/62 |

The 34 lost-content cases do not have a same-identity STOP observation;
they are unavailable, never assigned a fabricated teacher EOS margin.
Even among 62 retained free responses all 62 matched CONTINUE reads
and 62 STOP reads exceed the read drift limit; absolute margin drift
also flags 28 retained CONTINUE and 36 retained STOP positions.

No checkpoint is reconstructed, no after-the-fact candidate is called a
physical intervention, and no new training happens in this audit.
The raw ledger does not contain all owner tensors or alternative
teacher-forced trajectories. Actual Frontier 02.3 trial is separate.

Reproduce with verified source downloads:
```sh
python tools/probes/frontier_native_receipt_audit.py 1885-credit.jsonl.gz native-factorial-summary.json --native 1885-native.jsonl.gz --summary-only
```

[Measured aggregate and per-arm endpoints](historical-native-audit.json).
Omit `--summary-only` for all 96 row-level measurements.
