# V6 pre-Torch negative-control audit

**Result:** `PASS_PRE_TORCH_NEGATIVE_CONTROLS`, 8/8 checks at 2026-12-11 03:14 UTC. This is contract evidence only; it is not a live SNN forward.

| Injected case | Expected guard | Observed result |
|---|---|---|
| Skip one physical comparator tick | Episode enforces consecutive tick IDs | Rejected: `tick order/nesting` |
| Submit the same zone twice in one tick | Episode enforces one row per zone | Rejected: `duplicate zone` |
| NaN in preparation margin | Signal validator requires finite values | Rejected: `bad prep trace` |
| NaN in emitted spike row | Comparator/refractory/latch equality validator | Rejected: `comparator/refractory/latch mismatch` |
| Alter TRAIN-plan hash after spec creation | Protected child static contract | Rejected before model initialization |
| Change seed to an unregistered value | Immutable seed registry | Rejected before model initialization |
| Truncate final JSONL object | TRAIN reader JSON parser | Rejected with `JSONDecodeError` |
| Raise inside comparator tick context | ContextVar cleanup | Passed: active context is empty after exception |

The probe imported NumPy but **did not import Torch**, start a model, create a reservation, or consume a model slot. The live organism `evaluation_context` rollback remains a required check in the first eligible A/A model job. The disposable audit had two fixture mistakes before its successful run; both attempts and the subsequent corrected run are preserved under `output/logs/`.

Reproduce with the pinned SPEECH-013R Python 3.14.6 environment through `tools/limited_run.py --ram-pct 13 --cpu-pct 30`, invoking `output/audit_v6_negative_controls.py`. Full JSON, source and status fields are in [`v6_negative_control_audit.json`](v6_negative_control_audit.json).
