# Y15 — selective positive same-cue competing margin control
Shared cf7679d, same exact qualified A72 source-only task as Y08, both independent fresh-to-Yellow seeds3083/3091 × three regimes completed independent raw audits. Actual stable cue identity/role and opposite witnessed context choose prior local training feature bank; prior teacher target only enters actual historical margin, never address or inference. Hold Y08 STOP positive floor protection on ALL arms; ONSET pair stock, selective pair protect, and own-candidate same-norm stock-direction dose. For actual old same-cue opposite-context feature x_i and different observed prior target t_i, current target y, m_i=x_i^T(W_ti-W_y)>0, require gain(e_ti-e_y)x_i^T z ≥ min(m_i,.05)-m_i. Previous nonpositive competing margins unconstrained (unlike earlier hard Y06). Bounded exact local projection, no global W fit, no extra train ticks, native current errors/scores reconstructed independently.

| regime | seed3083 context/fact | seed3091 context/fact | total context/fact |
|---|---:|---:|---:|
|pair stock|8/8|8/8|16/16|
|pair protect|8/9|8/9|16/18|
|pair dose|8/9|8/9|16/18|

Pair protect prevents 37 predicted competing positive margin violations, actual0/90 protected instances vs stock45/95 and dose19/86 (different own states). All STOP positive floors also protected. **No direction-specific semantic advantage over norm-dose control**, paired same-cue contexts0/8 all; exact 2/8 held novel inverse combos both candidate and dose vs0 stock, not proof of generalized inverse (actual inverse trace absent). 16/32 context all; full fact18/32 candidate/dose vs16/32 stock. No strict A72, no B, no retention or default promotion. Y17 supplemental diagnostic actually found median fixed-read lower bound worse for protected pair .727 vs .458 stock/.640 dose despite exact positive-margin protection. Keep negative.

4,320 actual supervised train +2,680 actual free eval ticks, 822 scored native local updates, 432 captured fact events, 324 free panels, 1,509 complete full-vocab score vectors, 53,320 typed tensor receipts. Source/current fact negative gates remained exact. All 6 raw archives 638,817,255 bytes original, verified lossless manifest+cmp. 2 direct fixed same-cue/role/other-context selection tests PASS; independent Y08 training scope verifier extended only ONSET guard path with exact native CE reconstruction and independent pair constraints. No activation/main/G3.

Reproduce from unification root:
~~~sh
YELLOW_PYTHON=/path/python YELLOW_ASSETS=/path/assets YELLOW_OUT=/tmp/y15-3083 bash yellow/y15/launch.sh 3083 pair_stock pair_protect pair_dose
YELLOW_PYTHON=/path/python YELLOW_ASSETS=/path/assets YELLOW_OUT=/tmp/y15-3091 bash yellow/y15/launch.sh 3091 pair_stock pair_protect pair_dose
python yellow/tools/receipt_archive.py unpack yellow/y15/evidence/3083-pair_protect.native.zip /tmp/3083-pair.jsonl
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y15"
python yellow/y15/audit.py /tmp/3083-pair.jsonl --out /tmp/3083-pair-audit.json
python -m unittest discover -s yellow/y15 -p test_pair_credit.py -v
~~~
