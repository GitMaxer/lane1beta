# Y10 — frozen binary source context contrast on actual cue-only A72 (negative)
Transfer exact Purple P07 geometry, not its results: shared bce7df6, later synchronized 5d6bd64/85c3a62/cf7679d without modifying pinned native or training tree. Two independent fresh-to-Yellow seeds3023/3037 × raw/center/angular-sham. All six completed independent full raw audits. Same actual predeclared 24 source queries × three waves, original native stock projector, context training trace withheld but genuine source-qualified fact capture, same 16 held one-hop (12 wrapper, 4 inverse), six negative, same full vocab50,257. Cold eight actual training-only source observations form immutable catalog mean inside complementary 24D role-context block; true current cue/context receipts and native selected exact proposal checked before physical transport, no target IDs or extra partner literals, no teacher-based geometry. Operation/raw-query and identity block untouched. Source-only context mean no live recenter. Exact same pristine initial anchor and identical catalog/frame digest across all three regimes within each seed. Actual context input rotation .125 radians, identical norm; sham matches raw→contrast angular change on block but changes direction. Existing shared actual FactTraceBank, native recovery observer fix Y08, no runtime/default changes.

| arm | 3023 context/fact exact | 3037 context/fact exact | total context/fact |
|---|---:|---:|---:|
|raw|8/5|6/5|14/10|
|center|8/2|6/6|14/8|
|angle sham|8/6|7/6|15/12|

0/8 correct both same-cue forward contexts for every arm; 0/8 novel inverse for every arm. Context contrast improves separation **of actual cortical read**: mean within-cue cross-context cosine .997785→.992798 (raw→center) vs sham .998995; with fact trace .998440→.994399 vs sham .999414. This difference is real but still near-collinear. Exact learned name+EOS did not improve: no semantic or paired acquisition, no B, no activation. Fact mode often worse than withholding fact at existing onset despite actual unique captured fact authority. This motivates same-owner phase-selective apical contribution (Y12), not blind angle/gain escalation, arbitrary recenter or external readout fit.

4,320 actual train +2,462 free/catalog physical ticks; 821 actual scored SLL updates; 432 real captured native events, 12 facts/eight stable rows per owner; 372 actual free/cold/catalog/negative panels; 1,221 actual source contrast transports; 1,496 complete 50,257-vocab score vectors, 55,755 typed tensor receipts. All six terminal summaries independently reconstructed; geometry from real current typed source receipt, original native input, effective block and actual presented vector independently checked. Post-A held reads restore owner in every mode; no negative unique fact authority. Two focused tests (64 source-block matched norm/angle contrasts plus stale/fake frame rejection) PASS. All six raw archives exact lossless roundtrip; original 625,730,713 bytes. No G3 or main. Scientific rationale from [Mante et al.](https://www.nature.com/articles/nature12742), [Rigotti et al.](https://www.nature.com/articles/nature12160), [Masse et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6217392/): context-dependent computation and high-dimensional mixed selectivity motivate physiology-based tests; no claim their mechanisms or metrics are reproduced.

Reproduce from unification root with public pinned assets:
~~~sh
YELLOW_PYTHON=/path/to/python YELLOW_ASSETS=/path/to/assets YELLOW_OUT=/tmp/y10-3023 bash yellow/y10/launch.sh 3023 raw center sham
YELLOW_PYTHON=/path/to/python YELLOW_ASSETS=/path/to/assets YELLOW_OUT=/tmp/y10-3037 bash yellow/y10/launch.sh 3037 raw center sham
python yellow/tools/receipt_archive.py unpack yellow/y10/evidence/3023-center.native.zip /tmp/3023-center.jsonl
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y10:$PWD/yellow"
python yellow/y10/audit.py /tmp/3023-center.jsonl --out /tmp/3023-center-audit.json
python -m unittest discover -s yellow/y10 -p test_contrast.py -v
~~~
