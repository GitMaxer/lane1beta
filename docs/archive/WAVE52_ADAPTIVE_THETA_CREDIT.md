# Wave52 — Adaptive Theta & Episodic Credit Assignment

Research branch, active Flat/Lane1 only. No master checkpoint modification,
release or automatic selection of an experimental policy.

## Recorded Wave51 outcome

[Full Wave51 CI #363](https://github.com/GitMaxer/lane1beta/actions/runs/52198983448)
passed: 6924 collected, 2964 CPU contracts + 1006 Night Lab, 8 skipped, 43
subtests. [Native role addressing report](https://github.com/GitMaxer/lane1beta/actions/runs/52198983448/artifacts/18011312220):
same-scene lexical contrast at unmodified -50 mV threshold base, 2 train cases,
2 protected prompts, 2 rounds, 4 arms. Role binding reduced actual cue cosine
from 1.000 to .181917, replaced one ambiguous trace with two unique traces,
activated CA3 in both train prompts. Direct DHT receipt in 1/2 train prompts
for role+theta at prep tick 5 (score .3379, not probability). One consumed
associative-only window for the other. The positive episodic source had four
candidates (normalized score-softmax entropy .999787). All 16 post-training
responses were wrong, empty or "."; 0/8 correct train onsets. Training ticks
native/role/native-theta/role-theta: 50/48/68/72. No semantic generalization
or production checkpoint claim.

## Independent experimental factors

Use Wave51 role addressing in every arm, same fixed native sensory query
representation and the same spiking+hippocampus+dendritic modules.

* Fixed versus adaptive query preparation: after the two ordinary preparation
  ticks, at most six additional native one-tick query presentations. In the
  adaptive arm, stop only at actual current/retained DHT language evidence:
  validated owner and bound address, positive CA3/query support, query cosine
  >= .985, exact prefix and unanimous immediate next identity from eligible
  owners. This is a prompt-only consistency gate, not correctness proof.
* Associative deferral: during preparation only, the first real permitted
  associative-only hit can defer marking the theta window consumed; the next
  native tick still must pass its normal phase gate. One deferral per request,
  no phase reset, no direct DHT call outside the native gate, no live
  configuration/checkpoint fields. If the next hit is associative-only,
  consume the window normally. Note: this deliberately permits one extra
  search, not two completed recall windows, and may not recover a candidate.
* Native episodic contrastive credit: explicit owner-bound teacher scope.
  Exact-prefix and same-query positive recalled owner receipts must agree on
  immediate next token; it must match the observed content teacher target,
  and that token must have strictly greater native episodic candidate score
  than the strongest remaining candidate. EOS lessons use native CE unchanged.
  Let fraction = min(.5, max(0, (target_score - other_score)/target_score)).
  Consume exactly one current stamped coincidence prediction with real Mesh
  events, and only if its argmax is wrong, redistribute this fraction of the
  native CE negative mass to the actual winning foil. Preserve positive
  target credit, total negative mass, raw pre-update NLL and native modulator
  gain. The redistributed error enters the existing local
  synaptic route (projector, router, apical/temporal/mesh credit); no second
  forward/weight update, no new loss masquerading as NLL, no inference logits
  or EOS mask. Eventless/gated/missing/conflicted cases cannot create credit.

## Protocol

2x2x2 factorial: fixed/adaptive, deferral off/on, contrast off/on. Identical
reversible tiny native codec and pinned train opportunities, 2 rounds, 12
content + 4 EOS positions per arm; protected prompts scored only after
free-generation. Query mode identical for train and free generation; contrast
is absent from evaluation. Exact anchor rollback after each arm, budget all
physical ticks and record separate preparation receipts, defer/consume/direct
native events, retained evidence, actual applied contrast and conservation,
raw free-generation onset and exact recall. Record training cost separately
because physical presentation budgets are intentionally not equal. Do not
conflate math tests, native activation and measured language improvement.
Artifact: `wave52-native-adaptive-credit`.

## First native result and read-first qualification

[First Wave52 result](https://github.com/GitMaxer/lane1beta/actions/runs/52290845657/artifacts/18048576964)
(on commit 4d28b6ae): all eight arms trained 16/16 scored positions with
72 ticks each and identical final trainable weight hashes. All 32 post-train
free responses wrong (0/16 correct train onsets). Fixed mode returned "."
for one trained request and "" for the other; adaptive mode produced ""
for both. Adaptive stop observed at physical preparation tick 5 rather
than 8 for one of the two train prompts in all four adaptive arms; direct
DHT receipt retained, query preparation 8 -> 5 ticks, total corresponding
free run 12 -> 7 ticks (partly due to earlier erroneous EOS). Second
trained request still missed direct DHT despite one genuine deferral and
one additional permitted search. All 96 content lessons across eight arms
had no verified next receipt, so no contrast was requested or applied.
This is a nonactivation result, not a negative causal test of contrastive
credit itself. Early stop led to a worse EOS margin for the retrieved case
(-.00418 -> +.06239); no default promotion.

Follow-up diagnostic uses the exact learned state of the fixed arm and
both pinned training onsets independently. Read-first single native
cortical lesson: prepare query with hippocampal learning closed and native
reward delayed until after retrieval; then score through physical Mesh and
consume the ordinary native SLL stamp. No forced memory or fabricated
receipt. Contrast on/off share before-image, actual input/score fingerprints,
loss, physical time and physiological gain. Restore the learned anchor
after each; separately record actual DHT/search receipts, contrast
admission, applied mass, projector/mesh deltas and final weight hashes.
This is a controlled teaching protocol, not the normal training route.
