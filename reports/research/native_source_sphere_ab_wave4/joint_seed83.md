# Supplement: source-sphere joint STOP / CONTINUE margin, seed83

**Detached positive, not promotion.** The previous fixed 2× supervised EOS
weight changed no decisions on seed97. On a new fixed seed83, preregister
one paired objective: full-vocab CE + the existing ridge + 1.0 times the
sum of hinge penalties at raw margin 0.1. No tuning on this seed's heldout
results, and no search over coefficients. Run native flat 4×256 CPU, full
50,257 BPE, one thread, same tiny lexical panel. Runtime parent is exact
main `5abf6fb8920b6b1e00dad415f259095fef426ba6`; executable probe checkout
`379921e6e7b2d89de8fcf6efa8c42941336cc5c7`, runtime source SHA256
`595948f5deb8b19fd34a2e633140f9098ce5fcd4c66dc2eb6a48aac7d924cc89`.
No change to live runtime or trainer.

For actual captured decoder features x and raw linear W scores:

* STOP (teacher EOS): z[E] − max(z[k], k != E) **all 50,256 non-EOS
  competitors**, including unsupported immutable initialized columns.
* CONTINUE (teacher lexical token t): z[t] − z[E].
* Add `sum(max(0, .1 - margin_i))` on train events only to unweighted CE.
  Source spheres of all fitted columns stay fixed at original radii,
  unsupported columns stay byte-identical. The baseline uses exactly the
  same original anchor and the same A+B event receipts, without hinge.
  Both use 40-iteration maximum projected gradient with backtracking.
* Capture A from original anchor; fit A, evaluate A, then capture B only
  once under the A sphere candidate. B-only rollout omitted to fit the
  explicit CPU budget; compare two cumulative AB candidates. Each capture
  produces 8/8 eventful teacher positions with reconstructed native raw
  vector `x@W` matching actual native logits (maximum error **0.0**).
  Score train hinge feasibility independently using actual float32 native
  projection on original train features; evaluate free generation through
  the original greedy native decoder with no target or EOS override.

| Metric | Baseline CE | Joint margin |
| --- | ---: | ---: |
| STOP train margin ≥ .1 | 2/8 | **8/8** |
| STOP min raw margin | −.02509785 | **.100000739** |
| CONTINUE train margin ≥ .1 | 8/8 | 8/8 |
| CONTINUE min raw margin | .36202633 | .33285475 |
| AB first color | 11/12 | 11/12 |
| AB exact native color+learned EOS, A train/heldout | 3/4 + 1/2 | **4/4 + 1/2** |
| AB exact native color+learned EOS, B train/heldout | 4/4 + 1/2 | **4/4 + 2/2** |
| AB exact overall | 9/12 | **11/12** |

Initial A 0/6, A sphere fit 5/6 (4/4 train,1/2 heldout). AB joint retains
all 5 previously exact A responses, baseline 4/5. Baseline correct-color
repetitions on A-train-0-green and B-heldout-0-orange now emit learned EOS.
One heldout A green prompt still emits immediate EOS, target rank 2;
first-token performance unchanged. Thus joint margin is feasible on
these captured train rows and improves this one seed's actual free
termination, unlike 2× EOS weighting on the prior seed. This is not a
general language, G3, online continual learning, or multi-seed joint margin
claim. Both arms have 50,252 unchanged unsupported columns; AB max norm
errors 4.42e−9 and 4.14e−9 respectively. The baseline loss 173.5459→150.0103
and joint loss 176.8088→150.0418 have different objectives, not directly
comparable as loss gains. No eventless fallback. All non-W state hashes
unchanged and entire original owner and source restored exactly.

### Evidence

205 actual physical ticks including discarded target-free scout,
111.92s, peak RSS 993.2MiB. Exact source, initial/restored runtime and
capture hashes included in the receipts, with actual original checkout
identity. Raw SHA256:
`56f7afab6dcb3754a062f1b9381e456899387f49687e7cf8b014ff02a3ac3908`.
Gzip SHA256:
`6360c5ea154fbb4f3a6fed9f5570e5ea61432ca57c910804b538cd57bc2c2e09`.
`python verify_joint_seed83.py` independently checks receipts, source and
state restore, exact event keys/labels, raw train margin reports, and
reconstructs the summary. 15 focused tests pass, including direct
materialized full-vocab objective and strongest frozen rival, original
source norms, untouched bytes and paired AB stage wiring.

Reproduce with prior pinned public tokenizer assets:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/probes/native_full_vocab_retention.py --assets "$ASSETS" \
  --output /tmp/sphere-ab-83-joint.jsonl --zones 4 --width 256 --seed 83 \
  --through AB --sphere-only --sphere-ab-joint-margin \
  --fit-steps 40 --max-seconds 165
```

Replicate this exact objective without tuning on fresh seeds and broader
heldout lexical and role/assignment contrasts, then multi-token native
responses. Keep source-sphere constraints, native STOP and CONTINUE
raw margins and actual free EOS/lexical metrics separate.
