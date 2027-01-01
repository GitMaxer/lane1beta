# Y72 matched scalar-dose arm: native acquisition is not local floor survival

Known seed 3847: identical 2160 native training ticks, 216 captures,
72 scoped facts and 108 current recovered-source probes (648 restored
evaluation ticks). Dose uses the original native update direction
rescaled to the slab candidate's norm, not the protected direction.

Independent full W chain PASS: 255 actual updates after phase 1,
152 guarded ONSET rows; 251 realized historical floor drops,
143 previously-positive crossings, versus 359 original native
counterfactual floor drops at the same actual pre-update W.
Maximum rounding discrepancy 1.732e-7. Independent streaming
native receipts PASS; exact bounded raw archive round trip
592,750,935 bytes, SHA256 032f0333764db70d0cde5999e8ab10c9373bde36f7ba278f5602964084439d49.

| Arm | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Old | New |
|---|---:|---:|---:|---:|---:|---:|
| slab | 13 | 21 | 35 | 23/72 | 18 | 5 |
| safe ray | 13 | 19 | 23 | 20/72 | 18 | 2 |
| norm-matched dose | 13 | 22 | 36 | 41/72 | 34 | 7 |
| earlier Y64 stock (different probe schedule) | 13 | 26 | 39 | 44/72 | — | — |

All three current arms produced eventful speech and learned EOS for
all 72 final prompts. Dose retained 37 of 41 ever-acquired exact
facts. Protecting all historical local margins did not imply better
native speech; changing direction appears substantially worse than
the same update energy along native direction in this cohort.
The exact equal-probe stock and teacher-trust arms are still running.
No generalization, activation, or promotion claim. Read-aligned
learning and independent source evidence are under native test in Y86.
