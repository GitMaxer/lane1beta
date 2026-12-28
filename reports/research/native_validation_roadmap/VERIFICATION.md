# Opt-in roadmap verification

This entrypoint checks coexistence of the report-only experiments on the common branch. It does **not** run the native full-vocabulary training, CPU timing trials, GPU/device qualification, or change defaults. It is not the repository CI or a language-capability acceptance test.

- Exact source parent `4aa429014f4a06ddc96b5140081389e98d477b6b`; runtime Python source SHA-256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.
- Check a clean tracked descendant with only adds beneath this roadmap directory. Check imported runtime path and actual package digest, before and after the suites. The manifest explicitly enumerates all tested report directories, exact test filenames/counts and byte SHA-256 of their published receipt artifacts. Newly added report dirs, tests or receipt files require a reviewed manifest update, not silent auto-discovery.
- One serial CPU test subprocess per directory, its own temporary directory, single-thread math environment, disabled visible CUDA and pytest plugin autoload/cache, no optimized assertions. Source origin, counts, errors, skips and dependency/import failures are explicit. Missing or changed inputs cause a nonzero result. subprocess wall cap 120 s each. A few tests instantiate tiny native components, but no native experiment CLI with training/timing is invoked. 
- Geometry: verify all four compressed and decompressed SHA-256 values and ordering, concatenate raw bytes for the original receipt digest, check rows. Chronology independently recalculates 12 trajectory descriptors and native read hashes, not the unstored full logits. Semantic replays 70 independent recorded receipt cross-checks, not 70 new unit tests or learned successes. Snapshot selection reproduces the exact detached archived numerical analysis bytes. Per-anchor uses exact historical archived v5 member, reads it in memory only, and verifies its hash. TDR rechecks 94 pinned public input blobs and original published checksum entries, reruns the offline raw-receipt audit, compares exact ledger bytes. Only those receipt replays are claimed; digest verification alone is not re-simulation of the others.
- The previous Wave35 regression suite and the verifier's own fail-closed controls are counted separately from the ten report unit/control suites.

## Usage (explicit, offline after preparing public inputs)

Use a fresh clean checkout of this research branch, with the project Python dependencies already available (including PyTorch, NumPy, SciPy/HiGHS and pytest). The native semantic receipt probe imports POSIX `resource`, so use a Linux CPU environment such as the tested cloud checkout. Do not repair dependency failures by skipping tests. No BPE downloads, private model weights, user checkpoint or hardware are needed by this runner. On a user-owned Windows machine, follow the repository AGENTS resource limits for any actual native experiment, which is not part of this verification.

Prepare the exact two public archive files and the historical TDR input directory explicitly; the verifier performs no download and does not extract untrusted paths. The original source reports identify the immutable Git object locations. For example, from a checkout containing those Git objects, export:

```bash
git show 592a0134a5758ec39f599abcffb25c2ee0231e84:reports/research/native_basal_row_gain/receipts.tar.gz > /tmp/roadmap-basal.tar.gz
git show 5d2774dd99677c881d367152a816d39e40c0d6fb:reports/research/native_snapshot_codec_tournament/receipts.tar.gz > /tmp/roadmap-snapshot.tar.gz
```

If these objects are absent, fetch the exact pinned public commits or download the exact files identified in the [per-anchor report](per_anchor_gain/README.md) and [snapshot report](snapshot_selection/README.md); both compressed archives and the chosen basal member are checked by SHA. For the TDR directory, follow the [TDR report's](tdr_route_audit/README.md) explicit public fetch option, which checks its exact pinned manifest and produces a detached ledger. Reuse its resulting input directory; there is no implicit fetch in the integrated runner.

```bash
P=reports/research/native_validation_roadmap
PYTHONDONTWRITEBYTECODE=1 python -B "$P/verify_roadmap.py" \
  --basal-archive /tmp/roadmap-basal.tar.gz \
  --snapshot-archive /tmp/roadmap-snapshot.tar.gz \
  --tdr-inputs /tmp/tdr_inputs > verification.json
```

Exit 0 only when all source checks, expected test counts, receipt file verification and the replay checks pass. Exit 1 for any nonpass. The output JSON includes each suite's actual counts, status and subprocess output; never add historical replay counts to the number of new native experiments. The 120-second subprocess cap means a slower host can report a blocked timeout rather than fake a pass. Review the individual reports for actual experiment scope. The no-download checker does not infer a production go-ahead from any successful verification.

## Recorded combined result

Exact experimental head [b27642bc43064deca2682ae5f16c311876a960ec](https://github.com/GitMaxer/lane1beta/commit/b27642bc43064deca2682ae5f16c311876a960ec). One serial cloud CPU run, Python 3.12.16, Torch 2.16.0+cpu, NumPy 2.3.5, exit 0. No user machine, GPU, timed workloads or full repo CI. Runner source and manifest were copied byte-exact to their intended locations in the disposable checkout for the run; runtime and tracked tree unchanged. The final stdout is `verification_receipt.json`.

| Focused suite | Passed / expected |
|---|---:|
| branch_credit | 7/7 |
| chronology | 9/9 |
| geometry | 9/9 |
| mesh_temporal | 8/8 |
| metabolic | 3/3 |
| per_anchor_gain | 5/5 |
| runtime | 14/14 |
| semantic_stop | 2/2 (11 nested synthetic subchecks) |
| snapshot_selection | 14/14 |
| tdr_route_audit | 13/13 |
| **New report unit/control total** | **84/84** |
| Existing Wave35 historical native credit tests (not new) | 11/11 |
| Verifier negative/control tests | 9/9 |
| **All serial test cases** | **104/104** |

0 skipped, failed, blocked, or errored. 19 committed receipt artifacts SHA256/size verified; geometry four compressed parts and 48 joined raw rows reproduce original SHA256 `15b2d036b9c7ef4debbed37a7df25e7d4719e23dcacb394a70376ebe12bdf564`. Chronology recalculates 12 recorded channel descriptors and actual read SHA; full logits not stored. Semantic 70/70 offline native receipt cross-checks separate from the table; fresh-generation outcome remains negative. Historical basal tar member exact SHA check and all five tests pass; snapshot reanalysis byte-identical SHA256 `e8d90e4785606532ead2f75a1d4c0fae81d6cc578d8a2131a62682e416eb2ba4`. TDR raw replay exact ledger SHA256 `a352f725b3ba34d36dc53373fa2e39e0add3ac50a606166289604748f2e41ec6`; 94 public pinned blobs, 38,316,265 compressed/physical bytes and 59 published checksum entries verified. No prior receipt counts are new native training.

During verifier preparation, the initial outside-repo invocation exposed an eager default-root argument evaluation error; corrected before execution. First 7-dir preliminary serial run passed 55/55 plus Wave35 11/11. Then the final manifest expanded to all ten committed reports and the exact combined run above passed with no test or dependency failure. The runner's nine fail-closed controls verify malformed JSON, digest/length/gzip mismatch, unsafe paths, duplicate and link archive member rejection, source delta refusal and missing/incorrect/skip test results. No active runtime behavior was changed to obtain a pass. Full repository CI not invoked by this report-only publication.
