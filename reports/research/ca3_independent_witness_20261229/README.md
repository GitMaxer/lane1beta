# Independent directed sensory witness for CA3 role correspondence

## Decision and scope

The previous [role-certificate audit](https://github.com/GitMaxer/lane1beta/tree/e0f56305eb22101fb736c89a3d3bd3ad27a93fde/reports/research/ca3_role_certificate_20261229) showed that a reversible, structurally consistent map can still be coherently wrong (30/30 deliberately misaligned examples). This study separates **hypothesis generation** from **independent evidence of orientation**. The hypothesis is a native variable-span map; the corroboration is the order of independently supplied directed sensory events. It uses existing native circuits and does not change dimensionality or modify production state.

This is a **controlled synthetic sensor experiment fed to actual native Flat**, not an autonomous agent learning semantics from the real world. The simulator supplies known source-before-destination instrument order and the matching identities in 64D native BPE source vectors. That ordered evidence is external to the paired training text and not derived from CA3 recall or response labels; it is deliberately not independent natural data. Recovering a role is conditional on the instrument semantics and correct grounding of the input. Actual recorded `action_context` is the sensory boundary (a native copy of input), not a learned internal decoder. Native router/mesh/spike hashes are captured to verify physical execution, but are not interpreted as semantic measurements. No full response learning, A/B retention, free generation, real-world intervention or GPU claim.

## 1. Native hypothesis generation + disjoint ordered witness

[Prespecified plan](PLAN.md) and [fixture](fixtures.py): signals, alerts, notifies; five paired active/passive observations per relation, corrupt 0–5 by exchanging the passive source/destination while retaining the same participants. Generate candidates using [native fit_span_alignment](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/role_alignment.py#L290-L299) on each pair of calibration examples. No new semantic grammar or answer table. Five disjoint synthetic directed events for each relation provide alternate-form text and two physically observed ordered source/destination pulses, but **no paired canonical text or answer**. The score for a proposed ordered assignment is the 2x2 affinity matrix between native source-only span vectors and the captured chronological pulses.

For two roles, support requires both diagonal affinities >= .6 and diagonal sum minus off-diagonal sum >= .25; transposed assignment indicates contradiction. Otherwise unresolved. License only one candidate with >=4 of 5 distinct event IDs supporting it. No thresholds fitted. Simulated directed pulse perturbations are deterministic and orthogonal to the unperturbed native unit vector, at magnitude 1 or 2 before re-normalization (relative norms, not real-world SNR). Each is physically fed through Flat. Reverse order, erased order, omitted data and duplicated IDs are separate detached evidence controls.

Two seeds 71/72, three families, six corruption levels = 36 calibration regimes, 11 conditions each = 396 decisions. Evidence is intentionally reused in factorial controls, so these are **not independent statistical samples**. 90 two-pulse instrument captures, 180 actual native ticks; all chemistry/cortex/mesh clocks align; SLL updates 0. First experiment uses actual native physical input captures, with detached corruption/erasure of their order.

| Corrupted training pairs out of 5 | Pair-only majority, correct /6 | Ordered independent witness, correct /6 | Witness abstains /6 |
|---:|---:|---:|---:|
| 0 | 6 | 6 | 0 |
| 1 | 6 | 6 | 0 |
| 2 | 6 | 6 | 0 |
| 3 | 0 (6 wrong) | 6 | 0 |
| 4 | 0 (6 wrong) | 0 | 6 |
| 5 | 0 (6 wrong) | 0 | 6 |

Clean witness recovers at 60% corrupt training where two good pairs still generated the candidate, and refuses wrong-only candidates at 80–100%. One reversed witness or norm-1 orthogonal perturbation preserves those results. Two or three reversed witnesses, norm-2 perturbation, erased order, missing witness events or repeated IDs all lead to abstention in all 36 regimes. With four/five reversed witnesses, wrong candidate is licensed when it exists (24/36 regimes). This is an evidence-integrity failure, not an unexplained optimizer problem.

Downstream 648 isolated native CA3 component pair trials (three held-out entity pairs per regime, three policies, equivalent/contrast). Compare baseline pair-majority licensing, clean witness license, and all-reversed witness. Controlled response IDs are distinct for contrasts, equal for equivalent views; no label enters map selection. The admitted certificate drives the existing ordered source-only cue and native writer/trace.

| Policy | Equivalent shares /108 | False contrast shares /108 | First contrast traces preserved /108 |
|---|---:|---:|---:|
| Pair-majority | 54 | 54 | 54 |
| Clean witness | 72 | 0 | 108 |
| All witness order reversed | 0 | 72 | 36 |

Unlicensed map means raw source guard (separate writes in these examples), not blocked organism operation. First witness preserves all contrast traces; it does not restore all equivalences because correct maps from 4/5 and 5/5 corruption were absent from the candidate set.

## 2. Bounded hypothesis closure and two independent instruments

[Follow-up plan](closure_plan.md), seeds 73/74. Correct candidate may be absent from every fitted training pair, so enumerate the two bijections of **only actually induced native two-slot frames**; validate both inverse directions with the native span validator. No unknown frame invention or combinatorial search over arbitrary roles. An entirely mislabeled training set can now propose the correct permutation with 0 paired-example votes; two disjoint synthetic instruments must agree to license it. A/B use different participant pairs from each other and other splits. Both correct and reversed streams are **physically captured** in their own actual consecutive ticks. Verify observed vector hash against the captured input-boundary receipt, require distinct source IDs, event IDs and nonoverlapping physical ticks within and between groups. This blocks straightforward renaming/copy/tampering of a receipt, not cryptographic proof of genuine sensor provenance. Corrupted input before capture still produces a valid receipt.

36 regimes, eight conditions = 288 decisions; 120 two-pulse events, **240 actual physical ticks** (new seeds, input-boundary captures only, SLL updates 0). Both instrument reports agree under correct chronology, disagree with one reversed, and are coherently wrong if both reversed.

| Two-source condition | Correct decisions /36 | Wrong /36 | Abstain /36 |
|---|---:|---:|---:|
| Both clean | **36** | 0 | 0 |
| A reversed, B clean | 0 | 0 | 36 |
| A clean, B reversed | 0 | 0 | 36 |
| Both physically reversed | 0 | **36** | 0 |
| Missing B, duplicate frames renamed, payload reversal, reused A as B (each) | 0 | 0 | 36 |

Even when all five training pairs are wrong, 6/6 correct map recoveries by valid clean dual evidence; each correct recovered map had exactly **zero** support from original paired training data. Actual native CA3 held-out contrast/equivalence trials with 100% corrupt calibration:

| Two-source control | Equivalent shares /18 | False contrast shares /18 | First contrast traces preserved /18 |
|---|---:|---:|---:|
| Both clean | **18** | **0** | **18** |
| A reversed only | 0 | 0 | 18 |
| Both reversed | 0 | 18 | 0 |

All 18 contrasting write trials using the correctly recovered map have two distinct poles (same 64D) and preserve the original trace; no output label is used for evidence selection. Wrong dual evidence actually damages native local traces. This is the essential limit: provenance integrity and corroboration can stop one corrupted source, but a coherent common-mode error across both sensors remains indistinguishable from true orientation without further independent information. Never treat repetition/self-consistency as multiple independent witnesses.

## Research interpretation and next gate

Useful native direction: maintain a source-only temporal witness stream beside recall, regard CA3 as hypothesis proposer rather than truth owner, and allow role form proposals to be enumerated within valid existing structure rather than accepting fitting majority. In a real system, actual independent evidence could be direct data provenance, causal observations/actions, independently confirmed events, delayed feedback, or trusted corrections; their reliability and dependence must be explicit, not inferred from different network paths carrying the same input. A native raw sensory pulse plus a transformed copy is one source, not two. Simulated directed roles here are externally defined; the method does not solve abstract language without grounding, lexical scope, general semantic relation discovery, unknown frames or how to attribute a physical event to a textual statement. The two-source scheme is a conservative detached reference. No runtime, default, main or hardware change. Before promotion: establish genuine source isolation and event semantics, certify **pre-write** independent evidence, quantify coverage and false-acceptance tradeoff on actual trained states, verify provenance/rollback/persistence, acquire fresh A then test longitudinal A→B and free speech on GPU. Do not autonomously promote candidate maps from this report.

Primary scientific motivation (not direct validation of this mechanism):
- Locatello et al. (2019), [ICML](https://proceedings.mlr.press/v97/locatello19a.html): latent disentanglement requires data/model assumptions and supervision; a consistent representation is not intrinsically identified.
- Hyvärinen et al. (2019), [AISTATS](https://proceedings.mlr.press/v89/hyvarinen19a.html): auxiliary temporal or contextual information can provide identification under explicit generative assumptions.
- Brehmer et al. (2022), [NeurIPS](https://papers.nips.cc/paper_files/paper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-Conference.html): paired before/after interventions can make causal representation identifiable under stated assumptions; the current synthetic directed input test is much narrower.

## Reproduce

Native source pin `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`; main at publication 7a30b5f6a17fd754ae465d53cf2972f32e7eccf7 (no native source difference). Public BPE assets verified by both scripts, CPU one thread, actual torch 2.16.0+cpu. Total 420 actual physical ticks; no SLL credit updates. 756 controlled local CA3 pair trials, 684 factorial decisions (reused observations; not independent trials). 10 focused new unit/receipt tests + 15 existing native span/hybrid tests passed. No full CI or GPU qualification. See `summary.json` for aggregate metrics and uncompressed receipt hashes; compressed receipts include all captured vectors and hashes.

```bash
export PYTHONPATH=/path/to/pinned/checkout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_receipt.json
python closure_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_closure.json
python -m unittest -v test_witness.py
python -m pytest -q -p no:cacheprovider /path/to/pinned/checkout/tests/test_role_spans.py /path/to/pinned/checkout/tests/test_role_hybrid.py
```
