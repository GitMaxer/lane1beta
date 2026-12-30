# Y12 — same-owner phase-selective factual apical read
Shared 85c3a62 (later cf7679d), native/training tree unchanged. Two new-to-Yellow native seeds3043/3061 actual A72 under Y08 protect during source-only context training. All current acquired trace capture remains actual native and source-qualified, partner absent from input raw and BPE; exactly 72 captured events/12 distinct fact slots/eight stable rows per owner. Same trained restored owner reads all four choices: context no trace, full fact, qualified onset-only and qualified continuation-only. Phase gating acts only after exact current source/fact/prefix qualification, before existing native apical cue into physical Mesh. At onset the existing cue is actual source pole, never response sensory; continuation uses only actual committed predecessor when existing captured trace prefix matches, no response oracle. No output mask, forced EOS, external weights, extra learning or default change.

| mode | seed3043 name+EOS | seed3061 name+EOS | exact total | paired forward contexts |
|---|---:|---:|---:|---:|
|context withheld|8/16|9/16|17/32|1/8|
|full fact|8/16|7/16|15/32|0/8|
|onset-only|8/16|7/16|15/32|0/8|
|continuation-only|8/16|9/16|17/32|1/8|

All 32/32 actual first positions for context vs continuation-only exactly matched score, rank, physical frames and native receipt. Likewise full fact vs onset-only32/32. This localizes the observed degradation to redundant source-pole onset; continuation withholding does not account for it. Fact continuation authority used17 times after proper actual committed content in continuation-only,15 in full fact; on onset-only qualified continuation withheld. Every held response had genuine learned EOS and eventful decisions; improvement is first-content selection, **not an improvement of EOS**. Seed3061 first strict paired cue-only forward context pair under withheld onset, one pair only, not full A72 gate (0/8 held novel inverse). Negative current fact authority denied in all36 negative panels; no B/generalization/activation.

1,440 actual training +1,666 actual read ticks; 276 scored updates; 144 actual captured events; 196 true free panels; 678 complete decoder score vectors, 26,008 typed tensor receipts. Both independent raw audits PASS; exact Y08 common training/receipt audit reused on canonical derived subset (original full raw SHA separate). Full original raw archives 322,315,042 bytes, exact lossless reconstruction and cmp. 2 phase rule tests PASS. No G3 or main. Future direction: optimize contextual learning itself, not inject fact poles on every onset. Test whether continuation-only phase routing and selective positive same-cue competing margin can preserve correct paired content during continued learning.

Reproduce from unification root:
~~~sh
YELLOW_PYTHON=/path/to/python YELLOW_ASSETS=/path/to/assets YELLOW_OUT=/tmp/y12 bash yellow/y12/launch.sh 3043 3061
python yellow/tools/receipt_archive.py unpack yellow/y12/evidence/3043.native.zip /tmp/3043.jsonl
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y12"
python yellow/y12/audit.py /tmp/3043.jsonl --out /tmp/3043-phase-audit.json
python -m unittest discover -s yellow/y12 -p test_phase.py -v
~~~
