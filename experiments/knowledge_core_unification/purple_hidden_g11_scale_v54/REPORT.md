# Purple P54 — true hidden badge checkerboard and same-seed width attribution

Offline analysis of **actual immutable native receipts**, no new physical owner, no runtime, no change to default. Two independent 4×256 seeds 4051 and 4057; the 4×512 replay of 4057 is a same-seed shape contrast, not third independent replication.

P49's visible-color nuisance rectangle was not checkerboard; hidden G11 contains a genuine orientation×requested-role 2×2 design. With one fixed pair and template, swap participant orientation and requested sender/recipient role: actual badges follow (+,-,-,+) for the two same rivals, not an external label derived from inferred output. Both participant-reference and raw prompt/BPE witnesses confirm four distinct cells. See original [two-cohort result](https://github.com/GitMaxer/lane1beta/blob/262dd6cfff6a407dac39e492a3a7b93d06b9752e/ask-to-test/wave10-hidden-g11-replication-4057/RESULT-HIDDEN-TWO-COHORTS.md) and [same-4057 scale result](https://github.com/GitMaxer/lane1beta/blob/dd03d0d13e5c8843e6792878feb436d7385e9373/ask-to-test/wave10-hidden-g11-scale-4057-4x512/RESULT-SCALE-4057-4x512.md).

## New direct evidence

Nine compressed parts matched original manifest SHA256. Streamed all 15,015 JSONL records without writing expanded raw files; each raw stream exact SHA matched original published report, and complete owner restoration terminal checked. Recomputed all 768 known pre/post first full-vocabulary argmax from finite 50,257 FP32 score bytes, checked source, raw prompt hash, first native position/prefix/target, native exact+EOS. Negative unknowns outside factorial checkerboard are not evidence of abstention. Reconstructed 96 post checkerboards (8 ×4 arms ×3 runs), 672 complete seam rectangles (7 seams per checkerboard), 24 held cells and 6 held checkerboards per arm per run. Full per-cell and rectangle values and cross-width hashes are in RESULTS.json. No readout weights supplied, so no claimed affine W certificate.

| Run | Arm | Held exact + EOS /24 | Held positive same-rival margin /24 | All four positive rival margins /6 | All four exact + EOS /6 | Median held relative read interaction |
|---|---|---:|---:|---:|---:|---:|
|4051 256|stock|5|12|0|0|0|
|4051 256|key-only|9|19|4|0|.5422|
|4051 256|source|18|21|3|3|.4990|
|4051 256|matched sham|12|20|4|2|.5165|
|4057 256|stock|8|12|0|0|0|
|4057 256|key-only|12|20|4|0|.4093|
|4057 256|source|18|20|2|2|.4331|
|4057 256|matched sham|15|21|4|2|.4125|
|4057 512|stock|8|12|0|0|0|
|4057 512|key-only|12|20|4|0|.4227|
|4057 512|source|18|22|5|3|.4513|
|4057 512|matched sham|18|22|5|3|.4076|

The stock read interaction vanishes in every reported median, despite observed source distinctions. More relative interaction is not monotonic with all-vocabulary target acquisition. In particular at 4057-256 source is better on exact held responses despite **fewer** all-positive rival rectangles than sham (2 vs 4); key-only 4 has zero all-four exact rectangles. Rival-vs-full-vocabulary competition is the critical additional denominator. No new causal weight-isolation implied.

## Same 4057 width: competition against third alternatives matters

All 128 matched first raw-query, CA3-q and stored pole SHA values unchanged between widths. In each keyed arm (except sham) 8/32 first presented and first physical input bytes unchanged; stock and common sham 0/32. All 128 mesh/read bytes changed. Source gains 4 and loses 4 correct cells; sham gains 4 and loses none, so absolute source and sham end equal24/32. These are native exact content and EOS, not timing artifacts; all known first reads eventful. 

**Sham gains:** four Daniel-recipient nickel outputs; two pair-shift cells had already-positive nickel-vs-pair-rival margins at 256 (.307693, now .293823), yet failed because a third full-vocabulary competitor won. Actual global target margin changes −.079933 → +.003404. Other two cases that share the same trained motif do cross the rival margin through zero. The same kind of mismatch occurs for two source losses: the James-recipient brass expected badge beats its paired rival by +1.82805 → +1.37602, yet global target margin flips +.026656 → −.006269. Thus pair geometry alone can improve or persist while full-vocabulary decision changes.

All gains/losses are deterministic matched panel observations from existing 4057 executions, not four independent new facts. Margin changes are very small in some cases; avoid a robust transfer claim. The first changed downstream seam is compatible with read features, route/physiology, W trajectory or coupling, not proof which is causal. Existing original scale report had exact counts and comparison; the new part is the crossed role×orientation interaction and explicit pair-rival vs full-vocabulary margin decomposition.

**Next:** use same authenticated known/current source and a frozen baseline, compare target-vs-EOS and target-vs-nearest-third competitor under matched lawful read or credit interventions; require same actual teacher availability and W dose controls, held independent acquisition and old exact + genuine learned EOS. Do not select candidates using held-test labels or read truth into runtime. Do not confuse pairwise geometric distinctions with choosing correctly against all alternatives; don't widen D automatically.

## Reproducibility

```sh
python -B -m unittest -v test_audit
# choose directory on disk with >400MB free, not memory-backed /tmp
python -B fetch.py /path/to/git-checkout /path/to/archive
python -B audit.py /path/to/archive --out RESULTS.replay.json
cmp RESULTS.json RESULTS.replay.json
```
Five unit tests and the full native archive audit passed. No raw public blobs are republished in this directory; immutable pins and original manifests establish reproduction. Compare strips actual vectors, preserving exact hashes and computed outcomes. 
