# Y04 — actual source-conditioned contextual answer acquisition: negative

**RESEARCH ONLY / no promotion.** Fixed Y04 prospective `DESIGN.md` completed
all eight intended arms: fresh seeds 2971 and 2999, factorized/raw/sham/OFF,
actual native Flat4×256, exact underlying source, original scoped writer,
reader, transport and full 50,257 public GPT2 BPE vocabulary. The same seed
arms had byte-identical actual pre-A owner/source/output/full-score anchors
(2971 `957ce877aef8fc49d4ed8e800a939cac4523b5a36ff5b8a87c54872a0aeeea83`;
2999 recorded in all four independent audit receipts). No answer logits,
masks, target-based routing or external fit.

## Matched acquisition and negative outcomes

The memory anchor is explicitly selected giver/receiver, whereas the asked
output is the independently observed **other** partner. Four stable source
keys, two distinct partner answers per key; eight train cases and eight
unseen held wrappers. Each arm completed three fixed waves of 16 lessons,
48 actual source lessons/480 physical ticks, 96 attempted native teacher
positions. All eight arms: 384 lessons/3,840 physical training ticks,
768 teacher positions (736 scored, 32 eventless), 384 actual scoped CA3
writes, 216 actual free evaluations, 1,212 physical read ticks and 280 full
score vectors (14,071,960 finite FP32 scores independently rehashed),
13,116 typed raw tensor receipts independently rehashed.

Every arm ends with four stable rows: exactly four APPENDs, 44 subsequent
native trace results ambiguous, rather than fabricated unique answers.
All 16 train/held known reads per arm preserve source-authorized row (actual
apical trace ambiguous, never represented as unique), all three unknown /
ambiguous / conflicting cases per arm deny source authority. Exact native
owner/W/clock and sidecar restore for each real free evaluation. Distinct
physical context does not determine truth or teacher response.

### Factorized context survives actual training, but decoder expression fails

| Held/paired quantity, two seeds per mode | OFF | Raw context | Factorized | Sham |
|---|---:|---:|---:|---:|
| Same partner, exact train→held wrapper read | 16/16 | 0/16 | **16/16** | 16/16 |
| Changed partner, distinct context read pair | 0/8 | 8/8 | **8/8** | 0/8 |
| Held native EOS winner at first position | 16/16 | 16/16 | 16/16 | 16/16 |
| Actual held name + naturally learned EOS | 0/16 | 0/16 | 0/16 | 0/16 |
| Diagnostic best non-EOS content equals target | 8/16 | 10/16 | 8/16 | 8/16 |
| Mean native target-vs-EOS margin | −2.11691 | −1.68820 | −1.89931 | −1.64567 |
| Mean native target-vs-other-content margin | −.03013 | +.02428 | −.01340 | .00000 |

All 64 held and 64 train complete answers wrong; 0/32 newly acquired paired
held contexts across eight arms. Therefore the exact preregistered B
retention gate **does not start in any arm**: there is no acquired pair to
preserve. Do not write a retention success/failure claim for unexecuted B.
The non-EOS content rank is *retrospective diagnosis only* of the actual
full native score vector, never an implemented decoder mask or native
correct answer. Y04 establishes a narrow positive: factorized sensory
geometry's exact wrapper invariance and context separability survive the
actual 48-lesson training on both seeds; it does not yield a better free
answer. Raw has slightly better content diagnostics here (10 instead of 8
held targets as leading non-EOS). No optimization of raw/factorized from
these held results. Strong EOS competition, not exact context collapse, is
now a direct bottleneck for the factorized arm. The next controlled study
Y05 tests local actual STOP projector interference on previously observed
ONSET margin using the same task and matched-mass sham; no inference change.

## Reproduction

`probe.py` exact SHA in design; inherited native/source pins; Python 3.12.16,
Torch 2.16.0 CPU, NumPy 2.6.0; one thread. Use identical public GPT2 BPE and
same native source and source helper paths as Y03 including `yellow/y03`
for the factorized adapter. `--seed 2971|2999 --mode factorized|raw|sham|off`
with `--repo`, `--assets`, unique `--out`. Raw bytes, SHA256 and independent
scientific audits retained in `evidence/`, no private checkpoint. Local test:

```sh
python -m unittest discover -s yellow/y04 -p 'test_audit.py' -v
```

All five new adversarial audit tests pass, including forged acquisition pair,
source answer change, bad raw scores, duplicate panel and exact native
archived receipt. Previous Y01/Y02/Y03 suites remain unchanged and passed
at Y03. No G3, GPU, release, shared branch or main activation.
