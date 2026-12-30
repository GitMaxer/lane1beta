# G14 — причинный тест амплитуды и направления apical source context в реальном организме

**Итог: native transport локализован, кандидат source-preserving RMS residual отклонён.** После G10b повторно видно, что SWR действительно приобретает правильный source-specific onset score, а normalized score-context transport разрушает свободное выражение. Exact zero fallback на том же реально обученном SWR полностью устраняет разрушение, но не улучшает исходное выражение. Уменьшение амплитуды **без восстановления исходного source direction** не помогает. Ограниченный source-preserving residual уменьшает повреждение, но проигрывает как исходному fallback, так и matched source-deranged control. Это отрицательный ответ для семантической эффективности именно этого решения, а не для существования выученного промежуточного представления.

## Реальный нативный эксперимент

Свежий seed3641, pinned native UKC runtime, CPU 4×256, 12 уникальных source-keyed CA3 rows, 144 actual native lessons /1440 физических training ticks, real live trace `[content,EOS]`. Все шесть V4 ref-групп, два group FIT/CAL/HELD для **gate calibration only**, 24 exact literal sources (12 acquired source keys и их новые формы), teacher content absent from raw. Все отношения сначала реально приобретались, held не новая автономно приобретённая связь. Единственный common source-specific typed SWR onset replay, 144 действительных writer exposures от existing live trace[0], exact represented per-write Frobenius .01. Независимый пересчёт all sparse W before/after: 1.439999992 (native sum1.439999997), per-write .0099999979–.0100000016, no underfill; base/core/SLL W untouched. Все семь replay-context arms используют один и тот же actual replay owner/W, no repeated training. Обычная native continuation pos>0 untouched. Actual calibration from observed native intermediate scores only (без target и HELD): FIT median centered RMS .3178765774, CAL fixed alpha .1850013263. 192 реальных free reads, 1304 физических eval ticks, 240 точных full50,257-word score arrays. All192 actual onset context→actual fused vector→native presentation witnessed, exact common owner/W/clock/sidecar restoration, release prohibited. Wall1293.737 s.

| Arm | Free exact content+EOS /24 | Immediate EOS /24 | Previously exact retained /4 | New exact |
|---|---:|---:|---:|---:|
| no replay, typed source cue | 4 | 14 | 4 | 0 |
| learned score stock unit replacement | 0 | 24 | 0 | 0 |
| explicit zero → native source fallback, same replay W | **4** | **14** | **4** | 0 |
| calibrated pure amplitude replacement | 0 | 24 | 0 | 0 |
| fixed pure amplitude replacement | 0 | 24 | 0 | 0 |
| calibrated source-preserving residual | 2 | 16 | 2 | 0 |
| fixed source-preserving residual | 2 | 16 | 2 | 0 |
| **source-deranged residual** (matched own source/norm/angle) | **6** | 12 | **4** | **2** |

Gate-held partition (8 known acquired relation/form source rows, not unseen knowledge): fallback2/8, own adaptive/fixed residual0/8, matched deranged4/8. All8 arms genuine EOS event marker observed, но нельзя путать immediate EOS и правильный content+EOS. Old exact 4 overall deliberately weak baseline on this fresh seed; all actual losses/gains shown separately. Native intermediate learned SWR **12/12 strict top correct** over actual13 active columns from actual live trace, all corresponding actual score/context hashes match frozen inventory in all replay panels. This is native evidence of learned source→onset replay scores, not native free content correctness.

## Причинное доказательство транспортного узкого места

All24 explicit fallback reads under **real learned replay W** have byte-identical physical event receipts, first read, all full-vocab score hashes at every position, decisions and exact ticks to no-replay baseline. Thus merely having learned SWR is not causing the damage; **switch of onset source cue into learned score-context** is the active intervention. In no replay original flat scores → exact zero → native fallback source cue×resonance with norm1. In fallback learned nonflat actual scores are retained, but exact zero at context return intentionally invokes native source cue, reproducing all baseline physical/read bytes. Native ordinary continuation preserved as well; no direct logits injected.

All replay context interventions had same initial physical preparation as baseline24/24 but changed downstream read/score/physical when nonzero. Median actual native fusion geometry and full vocab margin:

| Transport | Actual CA3 context norm | Cos(fused, baseline fused) | Median true full-vocab target gap |
|---|---:|---:|---:|
| fallback | 1 | 1 | −.09457 |
| stock normalized | 1 | .91007 | −.53830 |
| pure calibrated | .18260 | .95170 | −.39173 |
| pure fixed | .18500 | .95184 | −.38889 |
| own residual calibrated | 1 | .998681 | −.10513 |
| own residual fixed | 1 | .998591 | −.11427 |
| deranged residual matched | 1 | .998652 | −.12230 |

Pure replacement shrinks actual CA3 context but still discards original source direction; both pure arms remain all-EOS. Source-preserving residual returned context cos≈.98338 to original source, actual angle median .182596 rad, actual fused input within cos .99868 to fallback, yet loses 2/4 old answers; the matched **wrong-source donor** residual at the exact same source cue, norm and angle24/24 improves by2 without old loss. This is evidence of high sensitivity to the direction of physical perturbation, not correctness of learned source residual. Calibration and fixed own arm identical aggregate; no semantic advantage. Reject G14 candidate and do not activate any sham or promote donor direction as model. Need source-consistent mapping from acquired apical evidence to actual native read/expressive state, not just better normalization; next possible mechanisms must independently qualify, preserve known source responses and beat matched sham on separate actual seed/source.

## Current shared branch comparison (post-test only, no candidate change)

Exact Wave8 `1dbfa15165d857758ebcba0caa091a28d31d968e:experiments/knowledge_core_unification/confidence_preserving_apical/transport.py` blob `8f04f0685b3f9b3bda9c9c16368bdbd6193770f3` is detached entropy confidence `c=1-H/ln n`, angular budget `min(.35,c*θ)` where θ is actual source→score-context angle, pure replacement magnitude c, opposite/orthogonal sham. Explicitly execution_permitted=False. Our G14 actual native policy independently uses FIT/CAL RMS `α=.35*rms/(rms+FIT median)`, fixed CAL mean, matched source-deranged residual, and actual physical/score controls. On exact already completed G14 actual score vectors and cues, applying shared Wave8 function detached after test: entropy confidence median .030215 (range .02156–.03361), nominal/represented angle median .042372rad (.029779–.047162), pure amplitude median .030215, versus G14 actual RMS angle .182597 (.171480–.190257). These are different dose scales, not duplicate native trial; smaller entropy angle is untested in actual organism here and **not** known to work. No posthoc held parameter selection.

Exact Wave9 `ee90b014e7483575809a9a0e7e0eca1262861e46:experiments/knowledge_core_unification/apical_angle_stability/stable.py` blob `5bf9f2a6d99edee3c4dfc13df93a02c54bb2cc19` independently replaces ill-conditioned near-zero FP32 acos verification by FP64 represented angle atan2, preserving residual computation. Post-test verification of all72 actual G14 source residual outputs (own/fixed/deranged) passes, max |actual represented angle−α|3.1800e−8. Thus current G14 failure does not come from that numeric verifier issue at .18rad. Smaller angles may alias at actual temporal codec; separate physical qualification required. Shared source read only, pinned runtime unchanged, no native shared Wave8 execution.

## Reproducibility

G14 raw JSONL SHA `3a67fce95cdae7c9a4714b72f63dbb7fdff929ab4d07996d1b96dff85c06be91`, lossless gzip `8283785def86b8ddfceb566b3a57a3c8346d6e5e112f99a350fefc203c90ebb5` split parts00–06; concatenate `cat results/G14_3641_RAW.jsonl.gz.part* | gzip -dc > 3641.jsonl`, exact decompressed SHA verified. No actual launch failure; initial component import-path failure separately preserved in frozen start manifest. Independent `audit_g14_context_native.py` passed actual144 acquisition/trace,144 replay chain/dose and12 score inventory source-only FIT/CAL gate, all192 actual context/fused/read/score/owner receipts, matched deranged source/norm/angle, native continuation unchanged. Additional `analyze_g14_context_transport.py` independent actual physical/source/fused/full score contrast; `compare_shared_apical_g14.py` exact detached shared code comparison, hashes/pins in receipt. Both actual source and native output/physical evidence preserved; no integration/main release.
