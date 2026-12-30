# Review card — full-history exact compact projector reconstruction (HDC195 + HDC212)

**Scope:** review-ready detached research candidate in multidimensional-orange, not a bulk integration request, native whole-owner restore, source authority, or resolution of older archive PR #45. No change to native defaults or main/shared production trees.

## Evidence and contracts

Actual source-private native seed8921 HDC174 source report, 36 actual teacher lessons, 67 actual scored local credit updates, 12 actual private lesson W pins. The common initial source palette is exact, and the canonical full mathematical credit ledger preserves the inputs needed to recompute each original FP32 projector update and verify every full pre/post score digest. A, B1 and B3 original full W digest all match after compact sparse replay. The full physical/teacher report is separate and checked in.

| Pinned artifact | SHA-256 commitment |
|---|---|
|Original native report HDC174_NATIVE_8921.json|a8b5bd20b66d1ddf039166f7c9293481642e5ec77b872c0a268217b7816b67a5|
|Initial encoder source TDR body|0ba109c60c9ccc8a5e792f57c3a89ea4fe6e47f7dc22438faf805e768764f47b|
|Encoder source pin|6f364b89d518af740c7f2b413a16e10a58839306ca5b98a8f1fb5036cb988a0a|
|Canonical palette body|e0300cb3f0903e48e1271ab83862c34d0aa9538f8c494d7438818b769ab5a645|
|Canonical full credit ledger|3badfd490dad05b02a18fe5c91e6029c69af0f599fdbcca443ac92797fbdda96|
|Initial full W|ffbcd28206f852a23c614136f64851b5430422a98a1f3d052443dcbf9e79465e|
|Common A W|48113b54ea962e49de2d80382c14d494413588203ed963505e360c0e3fa121e8|
|B1 W|e6be9611c5eb5d16e741a45913d845b7ff191c48363b50db2b85b99a9872a5fe|
|B3 W|e5f03e3bf3f2fe0a960ba0084abbe7452abbaf5cc55c816df69a58b257dbe9bc|

Palette4,350,115B + full mathematical ledger149,520B =4,499,635B. One dense W103,730,448B; three311,191,344B. These are reconstruction input vs materialized matrix bytes, not the same physical checkpoint. Same history-equivalent dense full credit vs compact full credit reconstruction: 8 isolated OS processes across four formats (two per mode), both full-credit modes exact all phase W, median process RSS 781.39MiB dense vs516.16MiB compact (~34% less). CPU timings fluctuate under concurrent actual native research. HDC195 10.82s one cold compact replay excluding source constructor/archive build; no whole organism performance/energy measurement. [HDC195_RESULTS.json](HDC195_RESULTS.json), [HDC212_RESULTS.json](HDC212_RESULTS.json).

## Clean reproducibility entrypoint

Exact original BPE assets required. The reviewer supplies the two files from the same authorized project/tokenizer source, not a substitute tokenizer:
- vocab.json SHA196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783
- merges.txt SHA1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5

Tested Python3.12.16, Torch2.6.0+cpu, NumPy2.6.0, single-thread CPU. Repo package dependencies must be available (pyproject.toml); exact proof refuses mismatched arithmetic/source bytes rather than re-baselining. The script inserts explicit repo-relative Orange/source/core/native paths, not temporary shared donor checkouts. Source report and manifests tracked in branch. The local binary archives were not committed; they are generated from these exact inputs or accepted read-only with external pins.

From repo root, with known assets directory and a fresh output directory:

~~~bash
B=experiments/knowledge_core_unification/orange_hdc
ASSETS=/path/to/exact/project/tokenizer
OUT=$(mktemp -d)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -P "$B/reproduce_projector_bundle.py" --assets "$ASSETS" --out "$OUT"
~~~

The generator builds the canonical original TDR source archive, initial palette and full historical mathematical credit ledger into the new directory, checks exact pinned digests, independently recovers compact phases, and writes REPRO_RESULT.json. If already holding exact pinned palette+ledger, pass both --palette and --credit (read-only inputs). Wrong parent source, actual report or initial W pin refuse. Do not overwrite an existing output.

Peak RSS verification for the full-history equivalent modes in separate processes, after fresh generation:

~~~bash
for M in dense compact; do
  PYTHONPATH="$B:experiments/knowledge_core_unification/orange_context:experiments/knowledge_core_unification/next_native:experiments/knowledge_core_unification/source_role_multiaxis:experiments/knowledge_core_unification/core:experiments/knowledge_core_unification/pole_writer:experiments/knowledge_core_unification/pole_witness:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric/integrated:experiments/multidimensional_knowledge/fabric:experiments/knowledge_core_unification/vendored_frontier:tests:$PWD" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python "$B/benchmark_phase_archive_process_rss.py" --mode "$M" --work "$OUT" --root "$B" --assets "$ASSETS"
done
~~~

Threshold is exact original digests; compare RSS/time on your actual machine, do not assume same timing.

## Separate optional storage contracts

HDC211 hybrid A snapshot+B suffix retains only 21 B update receipts, not 46 original A update receipts. HDC217 seekable historical per-lesson W snapshots retain no teacher credit history. HDC213/215 show mathematical replay exactness is distinct from current eligibility after source revocation and requires strict historical dependency closure. Keep all contracts explicit. No claim of whole native owner physical state restoration, current source admission, native generated language or #45 resolution.

## Reproduction status (09:29 UTC)

Both independent clean-source invocations actually verified: existing pinned binary archives, and **fresh generation** from exact project tokenizer bytes + checked-in raw actual source report. Fresh output TDR/palette/credit pins exactly match the manifest; both combined archives4,499,635B, 67 actual scored updates and 3 phase W exact, wrong parent/report/initial all refused. No temporary donor source imports used. Results [HDC219_EXISTING_RESULTS.json](HDC219_EXISTING_RESULTS.json) and [HDC219_FRESH_RESULTS.json](HDC219_FRESH_RESULTS.json), [HDC219_REPORT.md](HDC219_REPORT.md).

A separate clean compact full-history reconstruction of the fresh generated files passed all original W pins, actual peak527,908 KiB (~515.5MiB), consistent with the earlier measured compact process. Concurrent total time43.58s illustrates why timing must be measured independently on the review machine. [HDC219_CLEAN_RSS_RESULTS.json](HDC219_CLEAN_RSS_RESULTS.json).

Independent actual source seed16501 HDC198 separately corroborates the mathematical replay mechanism: 48 original trained credit records +7 horizon teacher +7 position teacher, 62/62 exact original pre/post score and actual final W pins in dense and sparse reconstructions. This is independent trained-owner arithmetic evidence, not a second canonical bundle or full language claim. [HDC198_REPORT.md](HDC198_REPORT.md).
