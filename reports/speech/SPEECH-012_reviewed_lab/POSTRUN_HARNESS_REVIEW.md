# SPEECH-012 — post-run harness review

## Scope

This review records two defects found after the single authorized model job. It reconciles the runner's derived status fields with the raw `cases.jsonl`; it does not rewrite raw evidence or claim a result that was not captured. The model job was not repeated.

## 1. Legacy SLL capture was rejected by the executed harness

The immutable executed runner is `run_speech012_executed.py`, SHA-256 `e0d185dfa790786385df3982083a7b279c63138ec9d5db4c76ffcecc7e953da1`. Its Legacy validation expected four eligibility frames and four recurrent frames. The actual specified route integrates four Mesh ticks but passes the final frame to `SpikingLanguageLoop.learn()` once. Raw records show `loss_status=scored`, `updated=true`, one `Mesh.learn()` update, and capture `{denominator: 4, ticks: 1, recurrent_ticks: 1, samples: 1}`. That is consistent with the final-frame SLL contract and a four-tick credit denominator.

The runner marked those valid calls `LEGACY_PATH_INVALID` before retaining the recurrent-weight delta. Therefore:

- Legacy's actual R delta was not captured;
- the paired exact-vs-Legacy update was skipped atomically for both seeds at alpha `.15`;
- the alpha `.15` exact arm has zero committed R steps;
- no Legacy-versus-exact learning comparison can be claimed from this job.

The lab-only `run_speech012.py` was corrected after the run to validate the one-final-frame capture while retaining denominator `4`. A regression test covers this contract. The corrected file was not executed against the model, and the original executed file remains separately preserved. Post-run pure/mock tests passed 18/18. There is no second model-job attempt.

## 2. Stale `pending` counter

The raw completion records show B completed all 64 scheduled attempts for each seed. The emitted overall summary nevertheless reported `pending=64`. The post-run audit derives pending as `0` from the completed per-seed summaries and preserves the raw value as emitted. No experiment was left running or unattempted; the discrepancy is a summary bookkeeping defect.

## Evidence handling

- `output/model_job_01/cases.jsonl` and the launch/resource logs are immutable raw outputs.
- `output/postrun_audit.json` contains derived counts and explicitly marks Legacy as not retained/compared.
- `output/execution_provenance.json` records exact code hashes used by the job.
- `run_speech012_executed.py` is the exact runner snapshot used for the job; `run_speech012.py` is the post-run corrected lab copy.
- Production source, production weights, physiology, event gates, checkpoint, and `Mesh.learn` were not changed.

## Disposition

SPEECH-012 remains `PARTIAL`: forward parity and exact-direction validation pass, while sequence-skill acquisition is not demonstrated and the planned Legacy comparison is blocked by the executed harness. Any future Legacy comparison requires a separately authorized job using the corrected capture contract; this package does not initiate SPEECH-013.
