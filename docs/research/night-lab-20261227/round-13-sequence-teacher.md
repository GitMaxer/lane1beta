# R13 — exact sequence-alternative teacher mass and separate termination/content
**Offline scientific diagnostic only.** Base
`24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee`. Native tiny CPU fixture with 32
registered output tokens (stand-in tokenizer, real physical owner). No
external teacher model, actual teacher probabilities or decoder training.
The declared alternatives and integer masses are synthetic controls, not
judgments of natural-language answer validity. No weights, inference policy,
G3 checkpoint, trainer or native state changed.

## Hypothesis and mathematical distinction

A single canonical answer is insufficient to encode variable valid response
lengths; blanket EOS suppression can contradict a valid terminal alternative.
Given distinct complete native content-token sequences (s) with declared
positive integer masses (m_s), append native EOS exactly once. At prefix
(u), let (M_u) be the total sequence mass below it and (M_{u,t}) the
mass whose next decision is (t). Target conditional
(q(t|u)=M_{u,t}/M_u). The expected **teacher-forced path product** NLL is

```
J = sum_s (m_s/M) * [-sum_i log p_native(s_i | s_<i)]
  = sum_u (M_u/M) * CE(q_u,p_u)
CE(q,p) = BCE(q_EOS,p_EOS) + (1-q_EOS) * CE(q_content,p_content)
```

The equality separates stop-vs-continue from content choice *conditioned on
continuing* without banning or changing EOS. Compute log p_continue as
logsumexp(non-EOS logits)−logsumexp(all logits), not log(1−rounded pEOS).
At a mixed stop/continue node, terminal mass and content mass can coexist.
A different quantity, `-logsumexp(-NLL_s)`, is the marginal NLL of the
**finite disjoint set of exact complete paths** under a common TF prefix
policy. It can reward concentrating on a single accepted path; it is not
the declared weighted expected NLL. As R07 showed, TF and production free
paths can differ due to state/FO/SON; neither TF objective is a measurement
of actual free-generation success.

Every path must use the exact native registered ID set (ordered logits),
nonempty content, unique complete token sequence, no embedded EOS,
positive declared integer mass. Retokenize complete teacher surfaces
using native tokenizer before constructing paths; do not identify
foreign token IDs or equate differently segmented partial-token logits.
Duplicate complete paths need explicit aggregation/provenance, not implicit
extra votes. A practical corpus should treat human acceptable sets and
teacher confidence weights separately, with actual source/license and
canonicalization receipt; not assign equal or arbitrary weights as facts.
Unrepresented teacher tail can carry unknown mass; **do not** renormalize
an observed top-k set and claim the full teacher distribution.

## Actual native experiment

Prompt "What sensory signals?", declared controls:
"neurons" mass2, "neurons integrate" mass1, "sensory signals" mass1.
Stand-in native codec gives [1], [1,2], [3,4], EOS31. Root mass4, [1]
node mass3 has declared EOS 2/3 and continuation token2 1/3; [1,2] and
[3,4] stop-only, [3] continue-only. Three native TF evaluations per owner;
shared prefixes observed repeatedly via actual native distribution, and
each repeated complete raw observer row (physical clock, ordered tokens,
raw logits, feature and physical evidence SHA) is exactly identical
despite different future declared answers. **9/9 repeated shared
prefix checks** across seed19,73 and silent19 control, exact same-owner
raw rollback after every TF path and free arm. 30 genuine physical ticks
per owner's TF paths =90 ticks, plus actual independent free14+8+5 =27,
117 total. Separate branch run, never forced answer during free decoding.
Each eventful native reported token NLL also agrees with independent
FP64 log-softmax. Raw evidence in [JSON](round-13-sequence-teacher.json).

| Actual native CPU owner | weighted expected full TF NLL | stop hazard term | continuation-content term | any-accepted TF path NLL | observed weighted mass |
|---|---:|---:|---:|---:|---:|
| seed19 | 8.78273239 | 3.48303661 | 5.29969578 | 6.93506493 | 10/10 |
| seed73 | 8.64693760 | 3.42295386 | 5.22398374 | 6.89437992 | 10/10 |
| forced-high-threshold silent19 | unavailable | unavailable | unavailable | unavailable | 0/10 |

Per-prefix factorization error max4.44e−16; sequence expectation equals
trie expectation independently. At [1] native EOS probability .03254/
.03394 despite target hazard2/3; even when hazard is corrected both
owners retain substantial content CE3.6384/3.3064 at that continuation.
There is no claim of actual role/generalization or EOS prevalence.
Native free seed19 emits decisions[0,0,0,22], budget stop; seed73
[8,31], learned EOS but wrong complete declared content; 0/2 exact
accepted outputs. Silent control actual no_mesh_event, decision list []
despite all TF opportunities physically attempted. No uniform/zero
loss substituted: complete scores and partial score unavailable if
no observed mass, position coverage 0. If only some branches are
missing, partial scored mass is explicitly not full objective.

## Tests and limits

13 dedicated CPU tests: seven malformed content/mass controls, missing
receipt and mismatched native vocab, partial silence, high EOS logit
(pEOS rounds to1 but continuation loss >1900 still finite), factorization
and expected path identity, two real native eventful/silent rollback
arms. No teacher probabilities acquired or training performed. Hidden
role annotations not used here; explore separately in other R13 probes.
A proper G3 pilot still needs full native BPE/tokenizer identity,
source-backed semantic sets and temporal provenance, held-out families,
actual native free-prefix benchmark, retention and assimilation x gates;
raw logits do not prove useful generation. No part of this probe enters
the production optimizer.

Primary research:
- [Kim & Rush 2016, Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/)
  motivates weighting complete sequence targets rather than substituting a
  single canonical path. Our exact small finite-set diagnostic is not
  their teacher sampling or NMT result.
- [f-Divergence Minimization for Sequence-Level KD, ACL2023](https://aclanthology.org/2023.acl-long.605/)
  motivates distinguishing complete path and token-local objectives.
- [Cross-Tokenizer KD through a Byte-Level Interface, ACL workshop2026](https://aclanthology.org/2026.customnlp4u-1.9/)
  identifies cross-tokenizer alignment as unresolved; this probe does not
  infer foreign logits from native IDs.
- [Span Representation Alignment, ACL2026](https://aclanthology.org/2026.acl-long.1522/)
  suggests aligning complete semantic spans instead of brittle token IDs;
  no foreign embedding or teacher alignment claimed here.

Reproduce: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests python tools/probes/nightlab_round13_sequence_teacher.py --output /tmp/teacher.json`.
Rank E4 I4 C1 R0 = **15**, offline objective/receipt experiment only.

## Additional exact native shared-prefix branch acquisition experiment

The same-owner exact duplicate-prefix observations motivate acquiring one
copy of each distinct prefix in an external TF-only traversal. Actual
native preparation performed once, use the same raw q-vector (verified
unchanged), actual per-prefix distribution, take a complete local state
snapshot at branching nodes, restore it exactly between siblings, and
restore the outer evaluation without omissions. EOS terminates that path;
continue-only child is visited separately. This diagnostic intentionally
follows the existing TF measurement, not free beam search; silent paths
remain unscored. It never uses a forced inference policy.

Each of all three native owners (including silent19) independently
matches every raw observed distribution, physical receipt, timestamp and
feature at **5/5 unique prefixes**, branches recover original full raw
snapshot and outer anchor exactly. Actual independent TF acquisition
uses8 decision positions +3 prefill receipts /30 physical ticks; trie
uses5 decision positions +1 prefill /17 ticks. **90→51 total native TF
ticks, 43.33% fewer physical ticks**, no additional change to any
previously reported objective or free outputs (all previous fields match
the first independent run). Including the additional 51 actual physical
ticks, this experiment performed168 ticks across independent, shared and
free arms. This is the first actual native query-count result, not a
production cache. Whole acquisition wall timing includes current hash,
snapshot/restore and Python overhead: 2.833→1.542s,2.901→3.416s,
3.198→2.320s respectively. One slower arm; shared cloud timing and tiny
fixture, no general wall/GPU speedup. Savings depend on shared prefixes,
physical prefill/dwell, storage cost and exact-state availability. This
must not reuse observations across different query/seed/role/clock,
changed weights, committed FO/SON policy, or altered prefix. Full raw
validation and costs stay charged. No actual trainer integration.
Rank E5 I4 C2 R0 = **16**, offline measured native acquisition cost.
