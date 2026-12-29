# Y03 — factorized partner role: exact wrapper invariance and causal separation

**RESEARCH ONLY / no promotion.** The new detached `FactorizedTransport`
extracts a 24D role-placed partner projection from the actual independently
witnessed literal BPE span and native sensory vectors. Unlike Y02, it zeros
the raw wording-dependent residual and reuses the original 0.125 rad native
Mesh tangent, current row receipt, and source/lease checks. No target IDs,
external model or fitted output weights. See `DESIGN.md` for fixed source
and factor/probe SHA pins and the predeclared crossed panel.

## Native results — independent fresh seeds 2963 and 2969

Both fresh Flat4×256 owners received the original mechanical stable-address
four-lesson training (40 physical ticks each, 8 teacher positions, 4 actual
independently witnessed CA3 writes and native traces). Then one source key
per row was evaluated for two distinct partners × two identical wording
families, four modes from the same exact restored native owner. This is not
acquired lexical training: as in Y02, all known first choices were wrong.

- 168 actual one-position full-vocabulary reads, all eventful, 1,008 actual
  physical read ticks (252 per mode across seeds, 126/mode/seed), 80 training
  ticks; 8,443,176 finite FP32 scores independently rehashed. 10,960 typed
  tensor receipts independently rehashed, exact native temporal path and
  independently recomputed role projection and tangent direction.
- 34 witnessed selected rows per mode across seeds (32 known plus two
  partner-revoked requests), exact row/query, actual unique apical trace,
  native owner/W/physical tick/bank/sidecar restoration. All 8 unsupported
  or revoked-row requests per mode denied source authority. All 30 no-op
  raw/factorized/sham negative and partner-revocation controls reproduce
  exact OFF physical observations and full native scores. Revoked partner
  permits no context transport even when the ordinary source row remains valid.

### Crossed comparisons on the same stable key

16 same-partner/different-wording pairs and 32 changed-partner pairs across
two seeds (8 and 16 per seed). Distinct exact bytes at decision time:

| Physical/read comparison | OFF | Raw context | Factorized | Sham |
|---|---:|---:|---:|---:|
| Same partner, different full read | 0/16 | 16/16 | **0/16** | 0/16 |
| Changed partner, different full read | 0/32 | 32/32 | **32/32** | 0/32 |
| Same partner, different complete native scores | 0/16 | 16/16 | **0/16** | 0/16 |
| Changed partner, different complete native scores | 0/32 | 32/32 | **32/32** | 0/32 |
| Same partner, different physical spike sequence | 0/16 | 8/16 | **0/16** | 0/16 |
| Changed partner, different physical spike sequence | 0/32 | 15/32 | **20/32 (16+4)** | 0/32 |
| Any changed stable recalled q | 0/48 | 0/48 | 0/48 | 0/48 |

Factorized input/router/Mesh and presented/raw decoder feature bytes are
also identical for all same-partner wrappers and differ for all changed
partners (both seeds). This means a source-grounded context can now survive
native physical transport while remaining exactly invariant to the two
observed wording families. It does NOT prove invariance to arbitrary
paraphrase, multi-token entity alias or novel relation types. Actual spikes
are seed-sensitive: second seed 4/16 despite complete read separation.

Mean changed-partner raw vs factorized native-read L2: .22637/.25146 (2963),
.22312/.26753 (2969). Mean full-score L2: 1.72823/1.99761 and
1.92609/2.25253 respectively. Same-partner factorized read/score L2 is zero
in both seeds (raw read .17410/.13707), not an approximate cluster score.
All of these are descriptive paired measurements on these authored source
families, not statistical broad semantic performance or global scaling.

### Negative language result

All modes **0/32** correct known onset across seeds. The native winner
never changes within the crossed pairs. Mean actual target-over-EOS margin
change vs OFF for factorized −.000802 and −.008707, raw −.002667 and
−.002181, sham +.006581 and +.005230. No improvement in learned expression
can be claimed; this is a qualified detached physical coordinate mechanism.
A same-partner identity under another relation type can still be aliased if
relation/scope is not independently represented. The next genuine causal
learning test must ask for different partner answers at an unchanged memory
anchor (explicit anchor role separate from independently offered answer role),
not simply learn to state an already unique selected identity. See Y04's
separate prospective design, with actual free exact name+EOS and a genuine
acquisition gate before retention B.

## Verified reproduction

Python 3.12.16, Torch 2.16.0 CPU, NumPy 2.6.0; one thread. Use the same
pinned native source/helper paths and verified public tokenizer as Y02,
including exact parent context transport and actual stable role controller.
The probe `--factor-sha` must equal the frozen design SHA, `--repo` must
match the inherited runtime source check, `--assets` the public BPE pin.
Fresh unique raw output for each seed. Independently re-audit the included
compressed evidence without native model imports:

```sh
for seed in 2963 2969; do
  gzip -dc yellow/y03/evidence/seed${seed}.jsonl.gz > /tmp/y03-${seed}-replay.jsonl
  python yellow/y03/audit.py /tmp/y03-${seed}-replay.jsonl --out /tmp/y03-${seed}-audit.json
  cmp /tmp/y03-${seed}-audit.json yellow/y03/evidence/seed${seed}.audit.json
done
```

Raw SHA256 `c515f3939d472956c2d0a8fcbc0ee9a7a08e2b4c00d7c57a123dc294204aaa37`
and `1fb8277ced657a558ddbd1fc17f5b72157aceed67cc269095016d0d599132f35`.
Raw run wall 575.85s/540.24s, not throughput gains. All 10 new focused tests
pass (numeric factor tests and adversarial full native audit including forged
partner, changed/rehashed projection, invalid score, duplicate and revoked
partner), plus existing Y01/Y02 regression. No G3/6GB/release admission.
