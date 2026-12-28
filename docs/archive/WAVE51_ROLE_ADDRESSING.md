# Wave51 — Role-Sensitive CA3 & Episodic Retrieval
Research branch only, no master-checkpoint update or release.

## Motivation
Wave50's reversible-codec contrast experiment (same scene, giver vs receiver
question) found identical presented Mesh input and raw scores after dendritic
imprint; CA3 traces became ambiguous after the second presentation. All 32
post-training free generations had no episodic recall; matched natural and
engineered threshold controls did not solve this. Native CA3 merges poles at
cosine >= .985. A separate native theta gate can deny DHT retrieval even when
episodes exist. Distinguish representational collapse from temporal availability.

## Experimental query modes
Default native query, training modules, trace conflict safety and inference
are unchanged. Explicit native decode modes:
- `role_address`: only for a prompt with a nonempty scene and request
  separated by the final newline, with at most 128 request tokens.
  Native token sensory vectors are converted to unit bipolar positional
  products (cyclic shift 7 per position), passed through the existing
  temporal transport; blend .35 scene/.65 request and unit-normalize.
  The chosen query bypasses nearest-pole collapse, reaches native preparation,
  decoder and training memory query identically. No target, role-keyword
  table, hand-authored response, alternate logits or forced recall.
  Nonstructured and explicit multi-hop prompts use the native address.
- `native_theta`: normal native address and six native one-tick query
  presentations after motor preparation. This is a fixed additional
  sensory/token-event exposure budget, not a phase reset, DHT bypass,
  forced recall, or guarantee of a complete theta cycle for all configs.
- `role_address_theta`: both. Scans still apply to native-address fallback.

A lexical structural address is not proof of semantic roles: paraphrases
can have different codes; finite-dimensional keys can collide. Additional
exposures consume energy/time and may change plasticity. No automatic mode
selection, no checkpoint fields. Explicit opt-in; no N-gram path.

## Test protocol
Reuse Wave50's reversible synthetic word/punctuation codec and tiny native
Flat with natural threshold base and deterministic spikes. Four arms on
exact restored source; identical two contrasted training events, 2 rounds,
12 content and 4 EOS positions scheduled in each arm, identical native
spiking + hippocampus + dendritic modules, no balance controller. Train and
free generation use the same respective query mode. Two untrained protected
prompts use native-address fallback, fixed post-decode evaluation.
Compare actual chosen cue cosine/hash vs original nearest cue; readout pole
trace statuses, native per-tick theta phase, gate blocks, direct recall
IDs/scores, consumed retrieval windows (may be associative-only); first
token source statuses, event-conditioned scores, onset and exact recall.
Do not equate retrieval candidates with a validated language cue or a
different hash with correct discrimination. All executed physical ticks
count toward fixed hard budgets; extra presentations deliberately cost
more, so compare those arms as additional-cost protocols rather than
matched-tick improvements. Restore and validate exact source after every arm.
Report artifact `wave51-native-role-address`; full trained anchor results
are not asserted.
