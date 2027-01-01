# P50 — reversible local role-bundle update, source-anchored detached control

**Detached reference only; not a new native acquisition, route, spike, or reader test.** Purple baseline `69a2b1a90c83e98840a9f255ed43c7bb7a7ae146`, common `4b3c39f0d51390fadbec9e7b0521d6777ab43c61`. Motivated by Kanerva 2009, [DOI 10.1007/s12559-009-9009-8](https://doi.org/10.1007/s12559-009-9009-8): a whole-record mapping for one field can corrupt unchanged fields; and by P47, where changed read geometry alone did not improve answers. The test addresses a *different, bounded* mechanical question: can a local facet change preserve the exact pre-cleanup role superposition and other fields without a full rebuild? It cannot address P47's native decision bottleneck.

The actual Purple [role_vsa.py](https://github.com/GitMaxer/lane1beta/blob/69a2b1a90c83e98840a9f255ed43c7bb7a7ae146/ziwago/cognition/language/role_vsa.py) defines four signed permutation-and-shift role operators on 8×256 binary sparse token codes, bipolarization and sum. Its source SHA256 is `aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed`. P50 mirrors those four operator constants and inverse in NumPy. Initial NumPy-only run was followed by an exact pinned native Torch CPU primitive parity run (Torch 2.6.0+cpu); see below. The same role transforms allow `B'=B+T_r(2(new-old))`; 5 active positions/block gives at most 10 changed bins/block or 80 total. Aggregate int8 is exact for four roles (−4..4). Transaction validation checks the explicit current owner, epoch, role, current aggregate SHA, old field and proposed new field SHA before mutation. The role edit receipt is externally supplied trusted data, not a secret or cryptographic authorization; this is not a native owner/lease boundary. Independent caller must validate semantic authority outside it. One-shot epoch rejection and immutable read copies are mechanical safety only.

## Actual archive-derived source fixture, not native vectors

Use the pinned [CA3 role certificate](https://github.com/GitMaxer/lane1beta/blob/69a2b1a90c83e98840a9f255ed43c7bb7a7ae146/reports/research/ca3_role_certificate_20261229/README.md) native component experiment's `receipt.json.gz`, SHA256 `218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`. It recorded source GPT2 BPE sequences from actual CA3 component trials, not physical ticks. Select all 60 replacement comparisons (30 seed71,30 seed72); only these fit the one-field edit. Their fixed supplied active/passive grammar permits direct parsing of original source spans; AGENT and ACTION unchanged, RECIPIENT changed; OBJECT is constant punctuation placeholder. Reconstruct **new experimental** sparse codes by SHA256 top-five per block over original BPE spans, not native code vectors. No answers, teacher targets or native logits drive the edits. The cleanup inventory is identical 19 opaque source-span codes for each arm, sourced from both endpoints; a supervised inventory diagnostic, not held unknown retrieval or inference. 30 unique directed span-pair tuples across 60 receipts; repeated parent seeds and reverse arrival repetitions are not independent semantic trials.

| Mechanical / read criterion | Local delta | Full rebuild | Whole-record sign mapping | Clipped-then-delta | No edit |
|---|---:|---:|---:|---:|---:|
| Exact new aggregate /60 | 60 | 60 | 0 | 0 | 0 |
| Edited role cleanup /60 | 60 | 60 | 60 | 60 | 0 |
| Other role cleanup /180 | 180 | 180 | 180 | 180 | 180 |
| Ties /240 | 0 | 0 | 0 | 0 | 0 |

All 60 candidate edit+inverse round trips are exact bytes. All 180 untouched stored slot byte comparisons pass; stale replay rejects60/60 and preserves edited aggregate60/60. Changed coordinate total4,656 (average77.6 per 2048). Whole global map differs from full rebuild at4,656 coordinates in aggregate. Yet **the two lossy controls also retrieve all expected fields against this small basis.** No improvement in cleanup competence established; it is a byte-safety and bounded update mechanism only. The architecture's signed mostly-negative sparse bipolarization differs from the original HDC dense random vector example; cannot extrapolate that paper's failures to this basis.

## Native role primitive qualification (same archive source spans)

After Torch 2.6.0+cpu became available, imported the unchanged pinned role_vsa.py by source-path and verified its SHA256 before execution. The native validate_contract() passes inverse, sign values, pairwise orthogonality, minimum shift64, all six noncommuting role pairs; operator manifest is recorded in native_parity.json. On the exact same 60 replacement comparisons and experimental sparse span codes (not native-produced token codes), actual native bind_role is byte-identical to the local mirror after FP32 cast 480/480, actual native unbind_role restores the original bipolar value byte-identically 480/480, pre-edit aggregate60/60, full-rebuild edited aggregate60/60, native delta via original bind_role60/60, inverse restoration60/60, adjacent stored role vectors180/180. Two complete runs byte-identical. This establishes exact parity of the real role arithmetic on the tested inputs, not native writer authority or inference. Adjacent *stored role* vectors remain exact; no claim that adjacent unbound composite features stay unchanged because cross-talk changes.

## Scope, costs, decision

Each comparator uses the exact same 2,048-byte int8 aggregate and candidate access; all can access all four old/new source codes and external metadata; local edit implementation additionally retains four dense 2,048-byte slot arrays (8,192 B, same logical slot storage available for rebuild) and copies aggregate atomically; it is not a compression win at full lifecycle. SHA, range validation, full vector diff, copy and Python dispatch still O(D); only actual changed coordinate *writes* bounded by80. No measured latency/energy or end-to-end memory advantage. The original Purple role code takes Torch FP32; exact conversion parity has been checked on these binary codes, not every possible data flow. Repeated edits stress 400 synthetic records; no drift relative to rebuild. Cancellation and overlap may make unchanged role read decisions fail in larger codebooks; this fixture did not stress capacity. Exact local update guarantees same aggregate as full re-encoding under unchanged operator and supplied legitimate slot data, not old learned readout competence across physical updates.

**No default promotion**. Candidate could become a mechanical reversible update primitive only after measuring native binding, coder, downstream quantization and actual writer receipts before any A→B training. Need compare true full-vocab retained A and acquired B, equal writer/role authority and learned EOS, independent owners; direct cleanup cannot be installed into generation. Reject stale or wrong owner/role/epoch, unsupported or multi-slot fact edits at the native authorization boundary. Test source register-only equal geometry vs actual physical learning; P47 and V17f remain higher-priority physical read/credit localization.

## Reproduce

From repository root (Python 3 + NumPy):
```bash
cd experiments/knowledge_core_unification/purple_hdvsa_factor_v50
python -m unittest -v test_factor.py
python run.py ../../../reports/research/ca3_role_certificate_20261229/receipt.json.gz --out /tmp/p50_result.json
cmp results.json /tmp/p50_result.json
# Requires CPU Torch, exact pinned source SHA. From this experiment directory:
python native_parity.py ../../../ziwago/cognition/language/role_vsa.py ../../../reports/research/ca3_role_certificate_20261229/receipt.json.gz --out /tmp/p50_native.json
cmp native_parity.json /tmp/p50_native.json  # exact repeat on tested Torch 2.6.0+cpu
```
Six focused tests (all passed) include exact inverse, every role, rejection before writes, no aliasing, tie refusal and 400-step random edits. Second complete archive run byte-identical. Native role primitives executed on CPU, but no whole-organism runtime or physical execution and no learned W changes, no shared or main edits.
