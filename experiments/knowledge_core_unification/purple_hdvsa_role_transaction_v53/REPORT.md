# P53 — actual encoder + role trace transaction; cross-talk localized before cleanup

## Question / scope

P50 proved additive local role edits with an experimental hash span encoder; P53 goes one step further: actual pinned native `CompositionalVSABPEEncoder.encode_token_id`, union used by the knowledge-pack capture entry point, actual `role_vsa.bundle_roles`, `bind_role`, `unbind_role`, native `_project_to_sparse_basis`, `k_wta_by_block`, and `token_code_to_projector_column`. Source files match Purple69a2b1a even after subsequent additive commits bf135c3. CPU Torch2.6.0+cpu. Component-only read, no physical ticks, SLL actual read or training, CA3 writes, external answer lookup, runtime hooks, or native authority claim. The 516D projected column is a **projector initializer**, not actual SLL read features or scores.

The original native role_trace constructs its own full bundle; it has no setter accepting a cached aggregate. P53's experimental adapter executes those exact downstream primitives on the local aggregate and checks byte-equal trace and 516D column against full `role_trace` for every role. Compute `bundle + bind_role(2(new-old),role)`; role slots are binary FP32 unions of actual BPE codes, including multi-token fillers whose support may exceed the single-token 40 bins. Aggregate and slot tensors are explicit private reference state; no change to default. Full 4-field source frames are given by the fixed grammar in the actual archived CA3 source receipt. Transaction checks trusted owner+epoch, exact old source digest and new source digest, old aggregate digest, full new frame digest, exactly one changed authorized facet; no answer token. External source acceptance/role truth is **not** authenticated here (the fixture authorization helper only simulates the receipt). Different source spans yielding an identical new role vector, or a collision with another differently named role span, cause a no-write refusal; repeated identical source spans can legitimately share a code. Existing source aliases at registration have not received a full-corpus audit, and the adapter is not a native registration API.

## Source and controls

60 replacement records from the exact published CA3 role-certificate compressed receipt (30 unique directed span triples; two seed cohorts, both orders), SHA256 `218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`. Archived source IDs and explicit active/passive grammar, same as P50. Encoders constructed separately per archive seed 71/72 using official 50,257 GPT2 vocabulary and merges, vocab SHA `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`, merges `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`. The current encoder code `d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b`, native role code `aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed` SHA checked. Not the historical organism checkpoints. Same source slot inventory/candidate access for delta, actual native full rebuild, no-edit controls. Trace correctness defined only as byte equality after shape alignment with native k-WTA of known role source vector; not semantic answer, holdout inference or literal parsing. First unqualified run incorrectly compared flat vs 8×256 arrays in independent correctness check (all called false); fixed by explicit reshape, no effect on parity/other calculations, two final runs exact.

| Measure | Local edit | Native full rebuild | No edit (post-edit expected) |
|---|---:|---:|---:|
| Exact target aggregate /60 | 60 | 60 | not the target |
| Exact trace relative to full /240 | 240 | 240 | only 180 old unchanged traces |
| Exact 516D projector column relative to full /240 | 240 | 240 | only 180 old unchanged columns |
| Edited RECIPIENT trace matches source k-WTA /60 | 60 | 60 | 0 |
| Untouched role trace matches source k-WTA /180 | 180 | 180 | 180 |

The central new observation: all **180/180 non-edited raw role-unbound vectors change**, as expected from bundle cross-talk, despite **0/180** changing after native cleanup, and **0/180** changed final detached projector columns. Adjacent stored role tensors all180/180 remain exact. All60 edited raw+cleaned+projected traces change. That is a real component-level dissociation between raw geometry and read trace—not evidence that the actual physical readout is stable. Local delta ties full rebuild on every outcome, while the no-edit baseline fails every edited facet. Thus the useful result is native primitive parity through cleanup, not new semantic ability.

Safety controls: 420 bad owner/epoch/role/read- and write-digest edits refused and unchanged snapshot; 60 multi-facet attempts refused; 60 replay refusals; 120 stale/foreign reads refused; 60 inverse admitted edits exactly restore aggregate/static state (epoch intentionally increases), all240 role raw/trace/column triples restored exactly. Static source vocab, BPE trees, base SDR bins, projection matrix and offsets unchanged in2/2 encoders. Two actual native ordered span union aliases ([1097,26419] and reversal) manufactured per encoder: same-role update refusal2/2, collision with a different-role distinct span refusal2/2; intentional same-span repeat admitted2/2. Union collision unambiguously shows code-order limitation; a receipt cannot encode a distinction absent in this role algebra. Earlier P50 literal fixture and native component qualification distinct.

## Cost/disposition

Aggregate8,192 B, four explicit dense FP32 slots32,768 B (total40,960 B before source span refs and provenance). Delta and full rebuild use same slot data; actual native bind/temporary full vector, code generation, digest and global allocation O(D), no measured speed/memory advantage, no biological or GPU inference. Read candidate cleanup still scans only the four current frame slots, supplied structure and authority. Exact output parity and edit-specific field contrast justify retaining the opt-in component as a qualification reference, not runtime adoption. Next test actual native source authority/lease one-shot with permitted role update, preserve current source/CA3 registration-only invariants (not tested here); then verify physical read/credit, full-vocab exact learned EOS and old+new retention on independent acquired states. No promoted default or main/shared edits.

## Reproduction

From pinned checkout root, official assets locally available:
```bash
PYTHONPATH="$PWD" python experiments/knowledge_core_unification/purple_hdvsa_role_transaction_v53/run.py \
 reports/research/ca3_role_certificate_20261229/receipt.json.gz /path/to/data/gpt2 \
 --out /tmp/p53.json
cmp /tmp/p53.json experiments/knowledge_core_unification/purple_hdvsa_role_transaction_v53/results.json
```
The fixed qualification includes absolute count assertions and transactional snapshot checks. Two final runs with the same Torch CPU version are byte-identical.
