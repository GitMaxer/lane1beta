# SPEECH-025 — lexical context preservation → genuine BPE free generation

## Decision and scope

S024 continuation: 64 free outputs, zero exact; first-token accuracy 3/32 Frozen and 5/32 Local W. At fresh first steps the correct subject beats the other subject on only 13/28 Frozen and 12/28 Local W. Do not repeat S024 or change W learning rules now.

The pinned Flat.compute_clause_attractor_poles() filters content_ids by decoded length >=3 and its fallback by >=4. Both exclude I / We. compute_stimulus_vec64 additionally uses weight .25 for short tokens vs 3.5 (plus position scaling) for content words. _prepare_language_query chooses poles[0]. These are source facts; full route may retain other cues. Locate actual first loss with minimal pairs before proposing production changes.

## Implementation and scientific matrix

Use existing S013R Python 3.14.6 venv, pinned source files and limiter, native 2x32, I-06 opt-in, deterministic membrane, recovery16. No full Flat constructor, production modifications, checkpoint, learning, position masks or external decoder.

New seeds 20263700 and 20263701. Twelve train, four held-out, four reserved prompts; all four subject/verb combinations in every family; subject minimal pairs differ only in the subject, verb pairs only in the verb. Use real project BPE. All six output IDs are always available. Split by context family; train CV leaves one of three complete train families out. These are small compositional continuation tests, not open-language benchmarks.

Six captures: 2 seeds x 3 query modes:
- native: exact original prepared query, no extra temporal transmission;
- lexical_residual: native unit query + unit balanced all-BPE VSA representation passed through native temporal codec, normalized;
- lexical_only: replace only the downstream language query with the balanced temporal-coded representation (causal upper control, not a deployment choice).
All modes execute actual native preparation first, including existing memory retrieval and physical priming. Then and only then choose the language query used in subsequent _language_token_distribution. No edits to CA3 or retrieval code. Balanced representation uses every BPE token with equal weight, native get_vec64, no word classes, no target IDs, no learned answer rules. query025.py is the implementation. Record raw query, exact filtered stimulus IDs actually used in retrieval, native pole, each token vector, balanced code, temporal code and chosen query. Initial physical preparation parity is expected across modes on identical seed/prompt; if not, report and do not claim clean causal isolation.

Each capture has 80 teacher-forced target positions (48 train, 16 heldout, 16 reserve); actual per-neuron traces retained. The labels are used only after prediction to feed the observed prefix, never in the query/feature/decoder input for the current target. Fresh-event gate unchanged. SLL.learn and Mesh.learn forbidden.

fit025.py:
- fit one shared representation (span/history/raster) and ridge regularization (.1/.01/.001) by grouped TRAIN CV, prioritize first correct, then verb, then all-token correct, then NLL. Candidate query mode chosen across both seeds by the same TRAIN criterion; if one seed blocked, clearly report partial. Commit selection before evaluation.
- evaluate own calibrated W and shared native W on matched captured features. These are train-fitted diagnostic heads, not online learning.
- six-class diagnostic rank/margin (no output masking) at input, onset FF, last raster, span, history, separately per position and split; stage probe uses train-only scalar RMS, centering, intercept solely for diagnosis.
- minimal-pair normalized distances for native/lexical/chosen query, input, FF, raster and SLL. Record retrieval-token collisions, full paired prep parity, support, eventless, common vs own readout.
- W only installed as frozen single SLL projector. No auxiliary logits, no target-conditional features.

Up to eight generation jobs: native and selected candidate x 2 seeds x heldout/reserved, only when train supports the vocabulary. Each returns only selected native SLL token to the next real physical step; limit 6 generated BPE IDs, EOS or eventless stop, no positional mask. The source feature/regularizer is shared across branches; own W trained only on TRAIN. Save actual text, all logits, first-token margin and target rank, fresh event, exact full sequence, physical prefix parity. Compare native and candidate matched prompts; no inference from NLL alone.

Do not turn this into another large tuning exercise. If first-token margin and exact generation improve on both seeds with no new eventless behavior, prepare a minimal integration proposal for preserving full lexical context separately from retrieval. If query gains vanish at FF or SLL, identify where using saved minimal pairs, propose the smallest next intervention. If only lexical_only helps, do not bypass production memory; use it to motivate a separate preservation path. If native preparation parity fails, distinguish that from representational effect. If neither candidate helps, stop adjusting W and investigate positional/role binding or temporal token processing.

## Execution

Unpack into a NEW lab reports/speech/ZIWAGO-SPEECH025_lab. Preserve all earlier markers and artifacts. No source changes outside disposable lab. Use provided files with retained names runtime024.py, route022.py etc; their contents are adapted to S025.

Run in PowerShell (replace project root if necessary):
```
$root = "C:\Users\yarma\Desktop\Ziwago18"
$py = "$root\reports\speech\.venvs\speech013r_py314\Scripts\python.exe"
$lab = "$root\reports\speech\ZIWAGO-SPEECH025_lab"
& $py -I -B "$lab\session025.py" --root $root
```
Controller runs seven addressed tests, six captures, fit, selected generation. Source pins and protected dry command checked for each job. Global markers `SPEECH-025-<kind>-<seed>-native_tree_center-<query_mode>.json`; any reservation consumed, even if child fails. At most 14 new model invocations. No retry of consumed slots. On resource refusal, stop all launches; a rerun of controller when resource available may continue only UNUSED slots, never refit after committed selection. If selection exists but fit incomplete, preserve and inspect; no implicit refit. Resource admission requires available >=5.5e9 bytes, cap >=2e9; limiter unchanged (55% total/40% free, CPU 40%, watchdog120s, 100s internal). Sequential only. CUDA hidden; one Torch thread. Avoid unrelated repeated historical testing.

At end, use summarize025.py on output if session stopped early; do not score absent generation as zero. Write DECISION.md with actual strings, first mismatch, margins, query/filter collision and prep parity, resource and provenance. Retain all trace files, heads, initial and final source hashes. Build evidence:
```
& $py -I -B "$lab\build_evidence025.py" --root $root --task "ABSOLUTE_PATH_TO_ZIWAGO_SPEECH_025_task.zip" --output "$root\reports\speech\SPEECH-025_evidence.zip"
```
Before returning, note which paths are actual vs mocked or source-only. No production integration; no Event Ledger or self-training until content signal and free generation improve.
