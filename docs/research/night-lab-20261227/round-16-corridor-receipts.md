# Round 16 — typed warmup/corridor evidence and optional phase anchoring

Base `0c79da9d3798c06abfe514c7b555b0cef2665e96`. Narrow validator-only change in `ziwago/organism/trainer_handoff.py`; no trainer update, new physical/chemical rule, new release policy, checkpoint/GPU/main/push. CPU PyTorch 2.6.0; actual reduced Flat 2×32. Scoring and warmup callbacks remain trusted independent evaluators, **not** cryptographic attestation or proof of language assimilation.

## E/I/C/R 5/3/1/0 = 14: zone address and clock types are not interchangeable

The plan validator accepted `False`, `0.0` and a scalar tensor containing zero as the address of zone 0 because Python equality admits them. Native `_validate_trace` did the same. This was not merely test arithmetic: run the existing Wave39 actual native single-module stage on the same paused tiny core, using genuine `ZoneEventFrame` results and only changing the zone address field returned by the warmup callback. A stage whose address has the wrong type could yield `PASS_STAGED_GATES, x=0`.

| Callback address for zone 0 | Exact prior stage result | Prior real fit ticks | Candidate result | Candidate real fit ticks |
|---|---|---|---|---|
| `False` | PASS_STAGED_GATES, x=0 | 1,2 | REJECTED | 1 |
| `0.0` | PASS_STAGED_GATES, x=0 | 1,2 | REJECTED | 1 |
| `torch.tensor(0)` | PASS_STAGED_GATES, x=0 | 1,2 | REJECTED | 1 |

All six arms restored the same actual complete raw runtime SHA `90d193db3192d531464f6ed96b71776e73c786b3d2b8d9511b0e8bb58080b615` from the exact anchored owner. Malformed plan address is now rejected during plan admission; malformed callback address rejected immediately after its first real fit tick, before another callback could proceed. Require explicit `type(zone) is int` and canonical ordered index; require strict nonnegative int start/count on trace admission, plus strict string case ID. Existing receipt tick check remains exact and continuous. Native bool budget test covers `False`/`True` numerical equality to zero/one actual clock; rounding/coercion is not legal.

## E/I/C/R 4/2/1/0 = 11: standalone corridor arithmetic could falsely pass missing/invalid evidence

Prior `_corridor_gate` directly ignored `zone` identity, treated truthy `active=1` as observation, ignored inactive cached nonzero rates, allowed missing feature keys/partial per-row zone arrays whenever other rows supplied coverage, and allowed zero minimum exposure to pass entirely unobserved zones. The actual stage runner already validates most of these before calling the gate, so this is a standalone diagnostic helper defect, not evidence that all these corruptions pass production runner. New shared row helper validates required finite feature and complete zonal inventory before reducing. Direct-gate legacy positional inputs lacking zone address still supported (presence requires canonical type/order), and minimum exposure must be positive for every zone. Existing positional helper may aggregate repeated rows and is intentionally not an independent chronology attestor; full `_validate_trace` handles actual tick clock, count and case chronology. No added calibration thresholds.

## E/I/C/R 5/3/1/1 = 13: supplementary phase metadata corroboration, not a phase-stability requirement

Acceptance receipt schema has **no required phase field**. It is not scientifically legitimate to infer awake, constant phase, or chemical corridor stability from missing phase alone. Existing valid legacy reports retain exact behavior. If an evaluator supplies the existing settling-diagnostic convention `chemistry_phase`, validate explicit non-null value against awake/NREM/REM enums. At the final row of each measured callback chunk, if the actual live phase owner is available, corroborate it against the current owner. Pure report checks and intermediate rows do not have historical actual owner phase receipts; their chronology is caller evidence, not certified. Absent or null phase remains unknown and cannot establish a phase-stability claim. No new required metadata or policy that prohibits phase transitions.

Real native controlled initial NREM dwell set 0.25ms before the boundary (existing R13 fixture), next physical tick crosses to REM. Actual frame tick1 and live phase both `rem`. Exact prior and candidate validate against *same measured receipt* with one metadata modification:

| Supplemental phase field | Prior | Candidate |
|---|---|---|
| correct `rem` | ADMITTED | ADMITTED |
| stale `nrem` | ADMITTED | REJECTED |
| invalid enum | ADMITTED | REJECTED |
| explicit `None` | ADMITTED | ADMITTED (unknown) |

Protected native evaluation restored exact aggregate SHA `8518250900bdc8a370c4b0e7ff59604122fbcba868ee9723933216c2e122b9cd`. Existing duplicate physical receipt rejection remains independently checked. This is format/ownership validation, not a claim that genuine NREM→REM can never occur safely.

## Ordinary actual stage parity and evidence

Load exact prior method from pinned Git object in a temporary namespace and run both old/new under same source identity and original paused owner. Actual normal stage receipts (outcomes, gate details, zone values, native frame tick IDs [1,2], all non-timing report fields) identical: normalized report SHA `311540f8f390ff6a3a9bb61098334f36140a54244d301817b83e1d61e944c2a7` both arms. Exclusions limited to incomparable measured wall-clock fields, **not** runtime state. Both arms restore actual aggregate state unchanged. This tests exact ordinary evaluation semantics, not language competence (existing native eventful stage fixture labels).

Reproduce with `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round16_corridor_receipts.py`; raw JSON evidence SHA256 `915f1975d7a1fc7b53d193e55cb7dc7cc761f8659c9714e93b78710b60a93615`. Regression suite `tests/test_nightlab_round16_corridor_receipts.py` includes true physical clock, strict address types, malformed helper evidence, legacy positional compatibility, unknown phase, and same-owner source-pinned parity. No G3 or online language learning evidence.

Regression gate: final R16 dedicated 17/17; focused previous handoff, trace acceptance, native rollback and warmup suite 68/68 including 16 of those 17 (69 distinct).
