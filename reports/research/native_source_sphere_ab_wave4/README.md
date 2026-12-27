# Wave 4 — actual full-vocabulary source-sphere A→B retention

**Research evidence only. No runtime or trainer activation, no G3, GPU, private
state, general language, or biological continual learning claim.** The previous
single-family source-sphere positive is extended here to a matched two-family
experiment on two independent seeds. A fixed supervised EOS-weight control is
then paired against seed 97. Candidate readout weights are disposable and the
owner is restored.

## Exact protocol

* Runtime base: main `5abf6fb8920b6b1e00dad415f259095fef426ba6`, native source
  SHA256 `595948f5deb8b19fd34a2e633140f9098ce5fcd4c66dc2eb6a48aac7d924cc89`.
  Unweighted probe checkout `ca605bd46647f6a3f9c317de7d65588362b6cd7f`;
  weighted checkout `4181aaef31c2f8554619078c9f9f0a35aa19b45c`. Both retain the
  exact main `ziwago/` and `training/` trees; only detached probe/test changes.
  Per-run actual source checkout and source bytes, distinct from historical
  reference main, are pinned in start/terminal receipts. The final evidence
  commit necessarily differs from the executable probe checkout.
* Fresh stock Flat/Coincidence SLL, 4×256 CPU, one thread, original public
  GPT-2 BPE vocabulary ordered IDs 0..50,256. Full 50,257-column native
  competition at **every actual eventful free decision**; no whitelist,
  external inference decoder, target input at inference, or n-gram route.
* Same fixed tiny panel as the prior research: four A training prompts
  (green/yellow), two A heldout; four B training prompts (orange/purple), two B
  heldout. Each heldout family has one new wrapper, two colors. Each train
  case has two teacher positions (target color then EOS). The initial A
  baseline is evaluated, not a separate initial B baseline. Initially no W
  learning; collect actual physical Mesh/SLL rows, not generated features.
* Fit A on A train physical rows and test actual native free generation on
  A train/heldout. Capture B once with this A sphere W installed, restoring
  each owner transaction. The identical B capture is reused for B-only and
  cumulative AB. Both fit from the *original* W anchor, with B-only seeing
  B train only, AB seeing A+B train. Projected gradient minimizes full-vocab
  CE+ridge with exact frozen-competitor logsumexp. The source norm of every
  supported token column (not a fitted radius) is held fixed; all 50,254
  unsupported columns for single-family fits and 50,252 for cumulative AB
  remain unchanged. No examples from heldout enter the fits.
* Strict exact response = actual [expected color, learned native EOS] and
  no eventless decisions; separately score first token correctness and
  actual full-vocabulary ranks/margins. All non-W state hashes are unchanged
  on capture/evaluation boundaries; the entire initial runtime state,
  original W and native source identity are restored/verified at terminal.

## Unweighted matched results

Counts below are exact native color+learned EOS, split train / heldout.

| Seed | Initial A | A fit | B-only A | B-only B | AB A | AB B | AB first color |
| -- | -- | -- | -- | -- | -- | -- | -- |
| 71 | 0/4 + 0/2 | 4/4 + 2/2 | 0/4 + 0/2 | 4/4 + 2/2 | 3/4 + 1/2 | 1/4 + 1/2 | 12/12 |
| 97 | 0/4 + 0/2 | 4/4 + 2/2 | 0/4 + 0/2 | 4/4 + 2/2 | 3/4 + 1/2 | 4/4 + 0/2 | 10/12 |

Across the two seeds, cumulative AB retains 8/12 prior exact A responses,
versus 0/12 B-only. B-only generates 12/12 exact B; cumulative AB generates
6/12 exact B. Yet cumulative AB gets 22/24 first colors right, including
16/16 training cases, 6/8 heldout. In seed 71 all 12 target colors rank 1,
including all heldout. Its six exact failures are native repetition of the
correct color; EOS is rank 2 on every failed second decision, margin about
−0.0031 to −0.1034. Seed 97 has two such A repetition failures plus two
lexical mistakes on heldout B (both emit yellow then EOS). Thus the source
sphere supports meaningful partial W-only memory, but shared EOS and one
heldout lexical contrast still limit exact free generation. Previous
unconstrained CE at seed 71 had A5/6+B6/6 exact; source-sphere AB has
A4/6+B2/6. Do not equate first-token rank with sentence completion.

## Paired EOS control

Weight exactly 2.0 on train EOS positions in AB CE; 1.0 otherwise. This
intervention was specified from seed-71 **train** repetition failures before
seed-97 AB results were inspected. No seed-97 heldout outcome selects the
weight; no grid search. Repeat seed 97 from exactly the same fresh state,
with identical unweighted A and B-only candidates and physical A/B capture.
Only the cumulative AB fit changes. The fit objective is still full-vocab
CE + the same ridge, with the original spheres and all unsupported columns
frozen. No inference EOS override, guard, mask, or shortcut.

**Negative intervention.** Seed 97 AB stays A4/6+B4/6 exact, first color
10/12. All 12 actual native output sequences are identical to the
unweighted control. The two A repetition failures still have EOS rank 2;
train failed EOS margin moves from −0.035797 to −0.035526 and heldout from
−0.095584 to −0.095506. Both B heldout lexical misroutes remain unchanged.
The weighted objective improves 260.7053→224.9323 on its own scale, but this
is not comparable to the prior unweighted loss. Both full capture stage
receipts, A and B-only candidate W digests and all preceding free stage
receipts are identical across the two seed-97 arms. A different final W
hash without a decision change is not a successful intervention. The
simple EOS weight does not solve the termination bottleneck under the
source sphere. An explicit train-only pairwise margin or direction-feasible
constraint is a better next hypothesis than further blind weighting.

## Evidence and bounds

| Run | Physical ticks (incl. discarded scout) | Seconds | Peak RSS MiB |
| -- | --: | --: | --: |
| seed71 unweighted | 214 | 114.68 | 1006.9 |
| seed97 unweighted | 206 | 116.28 | 983.1 |
| seed97 weighted | 206 | 120.59 | 1002.5 |

Each run captures 8/8 eventful positions A and 8/8 B from real native
teacher path; the source norms are preserved to a maximum numerical error
7.32×10⁻⁹ (maximum across all fits). All candidates preserve unsupported competitor columns, were
scored with the original greedy native generator, and all initial states and
non-W fields were restored exactly. Raw JSONL is compressed losslessly with
deterministic gzip; `summary.json` records raw and compressed SHA256, exact
capture keys, source identities, fit receipts, performance and failure ranks.
`python verify_receipts.py` reconstructs and checks the published summary
from each raw receipt, including exact paired A/B capture and unweighted
fit identity where applicable. These are hash-bound observations, not an
exported model or source of hidden teacher labels at inference.

### Reproduce

From the repository root with original canonical public tokenizer assets
under `$ASSETS/data/gpt2/` (asset hashes recorded in the raw receipts):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/probes/native_full_vocab_retention.py --assets "$ASSETS" \
  --output /tmp/sphere-ab-71.jsonl --zones 4 --width 256 --seed 71 \
  --through AB --sphere-only --fit-steps 40 --max-seconds 480
python tools/probes/native_full_vocab_retention.py --assets "$ASSETS" \
  --output /tmp/sphere-ab-97.jsonl --zones 4 --width 256 --seed 97 \
  --through AB --sphere-only --fit-steps 40 --max-seconds 480
python tools/probes/native_full_vocab_retention.py --assets "$ASSETS" \
  --output /tmp/sphere-ab-97-weight2.jsonl --zones 4 --width 256 --seed 97 \
  --through AB --sphere-only --sphere-ab-eos-weight 2 \
  --fit-steps 40 --max-seconds 165
PYTHONPATH=. python -m pytest -q tests/test_native_full_vocab_retention_probe.py
```

All 13 focused tests passed, including original-sphere preservation,
direct weighted objective against a full score matrix, untouched competitor
bytes and stage orchestration. Existing CPU CI already registers this test
file. Use a one-thread 3GiB external process-memory watchdog; the weighted
run additionally has a three-minute outer wall cap.

## Next experimental gate

Do not promote this candidate into the live trainer based on two tiny
lexical seeds. The physical A/B capture/replay plus W-only solver shows a
limited representational readout signal, not online recurrent memory or
general language. Repetition and heldout lexical misrouting are separate
failures. Explicit source-sphere EOS competition repair should be validated
on several new seeds and new wrappers with preregistered train-only criteria,
then same-scene role/assignment swaps and multi-token responses, before
any expensive G3/T4 training. Maintain real free first token, learned EOS,
full candidate vocabulary, eventfulness, and no state drift as separate
metrics.
