# V33 — label-free local query anchor at native full-prompt transmit

Started ~01:36 UTC. V29 same-real-BPE-bag role pair decisions were
invariant. Test a new target-free attention hypothesis: unique BPE
content token repeated in context and final question, exact occurrence
on each side. Symmetric window anchor ±1 (no direction-specific
preceding-color extraction), normalize weighted native VSA local
input (center1, neighbor .5) and blend native raw analog. No decoder,
answer list, target labels, output override or external model.
Matched angular sham rotates tangent while preserving cosine to
native. Hook is temporary and only runs on exact full-prompt
compute_stimulus_vec64 within strict evaluation; original analog
calculation and original single temporal transmit still executed once.
Malformed/nonunique anchor abstains; no production edits.

Two fresh fully constructed public BPE owners seeds 881/883,
16 teacher cases and 16 heldout per arm, native/full candidate 287
BPE IDs. All 32 full-prompt transmits observed in each arm, focus
32/32 applied, sham 32/32 applied; sent vector changed vs native
within each actual intervention, but **16/16 actual training feature
hashes bit identical to native** in each arm. 176 actual acquisition
ticks and 164 real free ticks each arm (1020 total), 48 free rollouts,
matched teacher cost. 2/16 exact, 8/16 first correct, 4/16 learned EOS
for all three arms; 0/8 both-order pairs, 8/8 first invariant per arm.
No evidence of useful influence. Source audit: full-prompt raw
vector then native clause/CA3 pole recomputation from content
subsequence, so full-prompt-only intervention plausibly never
reaches actual decoder coordinates. This is a **dead path finding**,
not failure of all role attention. Do not promote or add an
external bypass. V36 tests existing native consistent/angle prep
at actual pole, independently observe q/pole hashes.

Two focused CPU tests (unique anchor and exact angular sham).
Reproduce:
```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_anchor_focus.py
python tools/probes/deep_research_v_anchor_focus.py --assets /tmp/lane-public-gpt2 --seeds 881 883 --train-count 2 --holdout-count 2 --output-dir /tmp/v33
```
Parameter is research-only. The inspiration from native input
binding is architectural; [IBM VSA](https://research.ibm.com/publications/vector-symbolic-architectures-as-a-computing-framework-for-emerging-hardware)
provides the broader symbolic/vector context, not validation of
this particular heuristic.
