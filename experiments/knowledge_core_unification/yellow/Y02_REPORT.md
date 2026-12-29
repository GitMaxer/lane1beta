# Y02 — actual native context transport: causal physical separation, not speech

**RESEARCH ONLY / no promotion.** The stable CA3 address and witness contract
remain unchanged. We tested the existing, exact pinned two-stream context
transport in a disposable actual native Flat4×256 owner on fixed replication
seed2947 and fresh seed2953, not just a synthetic tensor/component. See
`Y02_DESIGN.md` for the frozen input panel, controls, source pin, angle and
probe hash. No native package, training default, shared branch or main change.

## Exact acquisition and paired evaluation

Both fresh owners received the same four native source-role lessons, 40
physical training ticks each, 8 teacher positions and 4 actual scoped CA3
writes/unique native traces. The context transport was not active while
acquiring that mechanical anchor. Each of 21 requests per seed was evaluated
on the identical restored post-training owner in three modes, fixed cyclic
order, one real full-BPE-vocabulary position. Owner/W/clock, source-row bank
and sidecar exact before/after each evaluation. The native seed2947 original
same-key collapse was reproduced. Seed2953 independently reproduces the
mechanistic observation with the same authored source family, not a held
lexical family or broad statistical generalization.

- 80 native training ticks; **756 actual read ticks**, 252 per mode across
  seeds (126 per mode/seed). All 126 decisions eventful; no eventless gate
  substitution, extra ticks or forced choices. All 24 known comparisons
  matched clocks in each mode.
- 126 complete native 50,257 FP32 score vectors = 6,332,382 finite scores,
  independently rehashed and checked against observed native argmax.
- 8,196 typed raw tensor receipts independently rehashed (4,098 per seed).
  Actual native temporal transmission joined by exact input/output digests;
  the recorded mixture independently checked against the declared tangent
  direction and 0.125 rad, not merely angle or output uniqueness.
- All 26 witnessed current selected rows per mode (24 known plus two
  partner-revoked requests) preserve actual row and unique apical trace,
  including identical selected query across modes. 16 unsupported/revoked
  row requests per mode denied authority (14 unsupported + two revoked row).
  All 36 context/sham non-admitted/partner-revoked controls are exact OFF
  physical frames, actual read and full scores. Partner revocation does not
  erase legitimate identity authority, but transport is refused.

## Same stable-key context pairs (12 per seed; 24 per mode)

| Earliest physical/read comparison | OFF | Matched-angle sham | Context |
|---|---:|---:|---:|
| Different hard recalled stable q | 0/24 | 0/24 | 0/24 |
| Different actual transported Mesh | not applicable | 0/24 | 24/24 |
| Different actual encoded temporal vectors | not measured as transport | 0/24 | 24/24 |
| Different input, router and Mesh physical frame sequences | 0/24 | 0/24 | 24/24 |
| Different real spike frame sequences | 0/24 | 0/24 | 13/24 (7+6) |
| Different presented/read features | 0/24 | 0/24 | 24/24 (12+12) |
| Different complete native score vectors | 0/24 | 0/24 | 24/24 (12+12) |
| Different native winner | 0/24 | 0/24 | 0/24 |

Same-key context is physically distinguishable without destabilizing the
identity address. In both seeds the sham changes the angle by the same
amount for a given original native Mesh state but introduces no source
context-dependent separation. Some context distinctions reach the readout
without an exact spike sequence change; this is not a claim that spikes
are the only path or that all physiological signals are equivalent.

### Partner identity vs surface variation (descriptive, not learned semantics)

The 24 context pair distinctions include 16 changed-partner comparisons and
8 same-partner wrapper comparisons. Both types are distinguishable; this
is not necessarily desirable for the latter. Mean decoder-read L2 for
changed partner vs same partner wrapper is .23555/.13994 (2947) and
.22528/.16450 (2953). Mean full-score L2 is 2.04312/1.22294 and
1.84778/1.33456 respectively. Changed-partner contrast is descriptively
larger, but a true context-invariant meaning test needs a crossed two-partner
× two-wrapper design at each unchanged key. Do not equate any distinct
context with correct role semantics.

### Negative language result

All 72 known first-position choices (24 per mode) were native EOS: **0/24
correct onset per mode**. There is no genuine free acquired answer or
learned completion claim after only four mechanical lessons. Compared with
OFF, mean actual target-vs-EOS margin change for context was −.01478 (seed
2947) and −.01096 (2953), positive only 3/12 and 2/12; sham +.01235 and
+.00573. This makes the physical separation a useful mechanism to study,
not an improved decoder or a justification for active deployment. No
externally fitted W, selected output mask, forced EOS or change to the
native source authority threshold.

## Reproduction and retained evidence

Python 3.12.16, Torch 2.16.0 CPU, NumPy 2.6.0; one thread. Use the original
pinned native repo and exact public GPT2 assets (the inherited acquired
runner checks their SHA256), same helper pins and inherited experiment
paths. Evidence below can be audited without importing a native owner:

```sh
for seed in 2947 2953; do
  gzip -dc yellow/y02_evidence/seed${seed}.jsonl.gz > /tmp/y02-${seed}-replay.jsonl
  python yellow/y02_audit.py /tmp/y02-${seed}-replay.jsonl --out /tmp/y02-${seed}-audit.json
  cmp /tmp/y02-${seed}-audit.json yellow/y02_evidence/seed${seed}.audit.json
done
python -m unittest discover -s yellow -p 'test_y02_audit.py' -v
```

Run the actual probe against the pinned checkout `--repo` (the runtime
hash must match) and verified asset directory `--assets`, with `--seed`
2947/2953 and `--transport-sha` as specified in the design. PYTHONPATH must
include the repo, source/frontier, source/zano13/experiments/relational_fiber,
source/main/experiments/multidimensional_knowledge/fabric and integrated,
core/chart, pole_witness/pole_writer/pole_reader, native_pilot and its
stable_address directory, context_transport and next_native. Use a fresh
unique output path. `test_y02_audit.py` includes exact archived receipt
replay, corrupt score bytes, forged row, false authority and duplicate
panel negative controls. Original 60-test Y01 regression remains separate.

Native raw SHA256 seed2947 `da10b5ef55016bdebb0b028291e430a0179ef9eb74dc85f80f8e8256a4898b46`,
seed2953 `eee817d9025eb3b941c6bc5329c314c844cfb7bbd3ff6143a84a4b5c65af0000`.
Raw compressed files and exact audit JSON are included, no private
checkpoints. Run wall 439.87s/433.91s, peak RSS 840,888/841,228 KiB;
these are research instrumentation costs, not throughput gains.

## Next gate

Keep stable identity/role recall separate from contextual transport. Test a
crossed two independently witnessed partner contexts × two paraphrases per
key, plus same-angle sham and context swap; compare a partner/role-only
transport with the existing raw-context residual. Test correct context
clustering under wording changes while maintaining row/lease invariance.
Then (only after the causal geometry/authority gate) try controlled native
A/B acquisition and protect old knowledge with explicit full-vocabulary
content/EOS margins and genuine learned completions. No broad main merge,
G3/6GB GPU or release admission follows from Y02.

Final local regression: all **5/5** independent audit tests pass; original
**60/60** Y01 component suite passes again and its complete receipt is byte
identical to `qualification.json` (SHA256
`7f2f942bf307234d23b36cb189716b2ab10e0fed57a7a167325d1ddf8c8c163e`).
Both raw streams were decompressed and SHA256-checked against the audits.
