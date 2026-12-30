# P25 — V23 native mechanical packaging parity, exposed4057: strict FAIL retained

Actual terminal `FAIL: actual packaged kernel vs exact old donor parity failed (retain raw, no retry)`. Frozen root V23 audit called as prescribed, unchanged. Result `complete=false`, `structural_parity=false`, `independent_efficacy=false`, `release_permitted=false`. No rerun, no guard change, no normalization, no alternative owner allocated. Only `source_cue` old and kernel_v23 completed their declared source/train/read panels; planned factorized_adaptive old/kernel arms did **not** run. This is a packaging parity experiment on previously exposed seed4057, not new independent efficacy.

## Observed exact receipt results

Raw 607 complete lines / 21,311,507 bytes, SHA `801d1b4f0aa442cd02e58d21fdfab466f1b3d12053e83141b9f83e1268e050e8`. Frozen audit verified 2878 typed tensor receipts, actual full ordered scores/argmax and clock evidence. Independent supplemental source auditor re-encoded all34 actual literal source BPE inventories and both participant/reference/query/context byte spans from pinned public GPT-2 assets; all four hidden badge answer IDs absent source inputs. Teacher one-token labels separate from source parser. It joined 58/58 actual committed full score/read cap hashes, all native scorer positions eventful, all 8 negative-read panels correctly refused foreign CA3/apical context (no assigned target), exact source and CA3 relation/traces to actual teacher steps. Source geometry norm and angle checked on actual q, treatment .35 rad.

| Actual completed per implementation | Old source_cue | Kernel V23 source_cue |
|--|--:|--:|
| Pre/post panels |10+10|10+10|
| Actual full 50,257 FP32 scores / committed reads |29/29|29/29|
| Actual free physical ticks |99|99|
| Teacher lessons / physical train ticks |8 / 80|8 / 80|
| Scored native content+EOS writer positions |16|16|
| Actual CA3 source/teacher/trace joins |8|8|
| Actual source transport count |48|48|
| W applied norm path |5.39196652173996|5.39196652173996|
| Mesh/vector/temporal applied path |.002621954466/.120734878670/.056218244823|exact same|

**Strict paired recursive diff** from observed raw, no ignored state fields other than outer grouping `implementation/mode` envelope: 281/281 nested actual receipts exactly equal. 10/10 pre panel whole receipts exactly equal. All 10 post panel receipts differ at exactly one path `/owner_after/owner` (aggregate runtime owner SHA) and no other leaves. The one aligned arm_terminal differs only at `/terminal/owner`. Actual observed W SHA (`543cb217…`), RNG (`dccd3dd4…`), clock80, source row ledger (`b372b183…`), native bank tensors and teacher/source/physical/read/decision/score bytes all equal within observed raw. This does **not** imply all internal runtime fields equal: aggregate owner digest differs, no durable leaf tree comparison exported. Old post owner `5511d7c507d3596d8f1fa45fa0437711fe7fdfe73d1f53557cf0b25c323272a1`; new post owner `4b7ef02cbd3106599de55da40f2df62ec76b0e8bfd7f15033a85aa02bbfef6a2`.

Per-read old and new exact local acquired-owner restore passed (including W/tick/RNG/sidecar). Old implementation then explicitly restored pristine original owner/W/RNG/tick0. No corresponding final new pristine restore receipt: strict comparison aborts before restore call; runner finally closes disposable core/runtime. No hidden semantic equivalence, no adaptive chart qualification, no release.

## Likely localization, not a proof or relaxation

Pinned shared `ziwago/organism/flat.py:4372–4381` actual ordinary learn_hippocampus path records `observed_at = datetime.datetime.now(...).isoformat()` in training pair provenance. Both actual waves report hippocampal=8, dendritic=16, SLL=16. Different real wall-clock training times make this candidate explanation plausible; previous audits V12 showed owner stamp differences from cache/provenance fields. But **actual V23 raw has only aggregate owner SHA, no field tree**, so cannot assert the specific mismatch is timestamp or that this is the only internal difference. Cache identity/version or another unseen runtime field cannot be excluded. Required next step under separately approved prospective diagnostic: before/after actual owner field snapshot export, independently rewalk exact typed leaves incl persistent W/bank/RNG/trace/cache and training metadata; prove exact same semantics only for explicitly characterized nonsemantic fields, preserve strict raw FAIL and do not silently strip broad metadata. No such native retry was performed here.

## Archived result

Frozen official command `bash launch_native_v23_parity.sh --audit RAW --out NEW` preserved output `V23_4057_FROZEN_AUDIT.json`. Additional independent actual source/read/teacher audit and exact recursive leaf diff in separate files. Archived two gzip sections (8 MiB +3,802,101 B) concatenated SHA `889c8ac13f9569019feb349075a4c0f7174d6b5738e8eac579b817e234813c6d`; readback recombined every persisted part and decompressed exactly original raw SHA/bytes/lines. Original raw and stack trace untouched. Source pin report and manifest preserve exact frozen runtime/runner/official auditor revisions. To reproduce without native owner:

```bash
cat results/V23_4057_RAW.jsonl.gz.part* | gzip -d > /tmp/4057-v23.jsonl
# from blue_hmce_engineering:
bash launch_native_v23_parity.sh --audit /tmp/4057-v23.jsonl --out /tmp/4057-v23-frozen-audit.json
# from P25:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit_v23_raw_independent.py /tmp/4057-v23.jsonl --vocab /path/pinned/gpt2/vocab.json --out /tmp/4057-v23-independent.json
python localize_v23_parity_difference.py /tmp/4057-v23.jsonl --out /tmp/4057-v23-diff.json
sha256sum -c SHA256SUMS
```
