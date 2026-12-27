# Night Lab round 07 — native causal prefix perturbation, content/EOS and recovery

Exact baseline: `97aa3a3aab1ff2b5baf0ecd2a70e4e447c758b38`. **E4/I5/C2/R0 = 16**. Observation-only reduced CPU fixture: meaningful actual-native evidence, high value for response-aligned trainer diagnostics, modest experimental cost, no living change. No G3, GPU, actual training, production/trainer modification, gold/inference masks, hidden reset, language-quality or release claim.

[Probe](../../../tools/probes/nightlab_round07_prefix_response.py), [complete JSON](round-07-prefix-response-evidence.json), [regression tests](../../../tests/test_nightlab_round07_prefix_response.py).

```bash
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round07_prefix_response.py --output /tmp/round07-prefix.json
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_round07_prefix_response.py tests/test_native_generation_protocol_seam.py tests/test_wave37_sequence_and_eos.py tests/test_wave13_eos.py
```

## 1. Control seam: match the real prepared state, never infer from a teacher prefix alone

Run unmodified public `pure_neural_generate_response` from exact same disposable owner state under evaluation context, greedy beam_width=1, branch_factor=1, actual native 32-column initialized (untrained) CoincidenceLanguageLoop. Round05 native 3×128 Cortex fixture, six physical ticks per token, actual prompt "What sensory signals?" via the tiny fixture tokenizer; no assumption of real language competence. Two baseline anchors (seed19/c_m=.1 and seed73/c_m=1) were preselected for usable events. Actual learning disabled via evaluation context; weights not adjusted to force any target. A read-only class-scoped observer captures raw full-vocabulary logits, native read, actual physical spike rasters, fresh final source identities, route and afferents, post-Mesh activity, selected end-state numerical components and SON state. Actual native `decoder_input(last_features) @ w_projector` exactly reproduces observed raw score; no sampled denominator. Independent stable Python ordering and softmax verify native EOS ranks/probabilities.

At the sole native beam entry, pin the complete original prepared runtime (after real fast adaptation release, prefill and SON reset; tick2). Then replay exact actual selected prefix from that same prepared owner, with native distribution and same calls to `_mark_fo_phrase_boundary` and actual SON observation on every prescribed non-EOS event. No modified scores or masked EOS, no use of selected tokens as hidden inputs beyond the normal emitted-prefix/context path. For each replay arm use fresh evaluation transaction, restore exact prepared state and exact original owner SHA. Actual greedy repeat with no observation wrapper yields identical decisions, stop reason and full final runtime SHA inside evaluation, and exact original rollback outside.

Across both ordinary greedy fixtures, 5+5 distribution positions match raw logits, decoder read, actual physical receipt and measured end-state components **bitwise** between free generation and matched replay. Third natural EOS fixture (see section 4) adds one exact terminal-position match. This gives a small concrete positive control for a *production-aligned* fixed-prefix protocol, not an assertion that historical `teacher_forced_likelihood` equals free generation. Historical teacher forcing prepares a different policy and does not commit the production child; existing seam regression covered in test gate.

## 2. Causal alternative-prefix response with prescribed common continuation

At the common position0 native read, choose top content and strongest other content from full actual ranking. This is a controlled intervention, not semantic gold/response correctness. The original native output distribution remains unchanged (including EOS). Commit alternative content token only in the offline arm after a genuine event, then feed identical prescribed content suffix IDs [2,3,4,5] through exactly the same branch commit methods. Stop immediately on event absence. A branch whose raw EOS would naturally win, but is deliberately prescribed non-EOS content, is explicitly marked `raw_eos_would_stop` and is strictly off-policy. No production recovery policy, hidden reset or token ban. The common suffix means identical *latest* content token but different historical prefix; subsequent physical paths can diverge or converge. Measure actual end-state/receipt rather than just token equality.

| Anchor | First alternate IDs | Position1 raw score L2 | Position2 | Position3 | Position4 | Residual fraction at position4 |
|---|---|---:|---:|---:|---:|---:|
| seed19 | 0 / 11 | .296049 | .182791 | .095709 | .078544 | 26.53% |
| seed73 | 8 / 2 | .321529 | .191652 | .098350 | .132916 | 41.34% |
| seed4 (EOS control) | 22 / 28 | .318053 | .170821 | .092290 | .088946 | 27.97% |

All position0 receipts are exactly the same within each pair; no state reset during continuation. Seed19 first changed window has 0 spike-cell changes but 14 final-source changes; even position4 with no changed spike/final-source cells (actual analog activity and trace/history can still differ), raw scores remain distinct. Argmax converges by position3 (both ID0, then both ID11). Seed73 always chooses ID8 in raw argmax for both arms even though actual changed spike cells are 340→484→120→257 and changed destination-source cells 173→340→133→208; score distance rebounds at final position after initial decline. Seed4 changes 512/1024/384/236 spike cells, 375/618/173/161 final-source cells. Do not equate identical tokens or a decreasing score distance with restoration of physical state, and do not infer monotonic recovery from a small first interval.

Independent raw full-vocabulary rank and non-EOS content-only rank are both recorded for every prescribed token position (including NLL, raw target-vs-EOS margin and target-vs-best-other-content margin, EOS probability/rank/margin). For example seed19 base content at position1 prescribed ID2 has full rank32/32 and content rank31/31; all seed19 common suffix positions in both arms remain non-top1 **even if EOS is excluded**. These arbitrary fixture tokens are a defined intervention, not a language task, so this is not a quality statistic. It demonstrates how to distinguish poor content margin from apparent EOS loss instead of assuming they are one problem. Native inference has no EOS penalty and no content mask; excluding EOS is only reporting.

The normalized residual fraction is `||scores_left[t] - scores_right[t]|| / ||scores_left[1] - scores_right[1]||` on actual same-position distributions; not a trained recovery metric, not guaranteed monotonic. Do not claim exact recovery unless matched raw read, score, physical event receipt and measured end-state vectors coincide; even these would not prove identity of every dynamic state field. All arms restored actual owner state exactly by transaction at their conclusion, separately from any observed within-trajectory recovery.

## 3. Same-prefix commit-policy causal control

The second matched replay uses actual prescribed free tokens, same exact prepared anchor, but does not apply the FO/SON branch commit. This is reference-prefix/no-commit isolation, **not** a new historical teacher-forced implementation. Both ordinary fixtures (whose free path contains no punctuation) have exactly equal native physical/read/score observations over five positions under this policy, while SON state hashes diverge after position0 (SON steps difference −1, −2, −3, −4). Output parity alone cannot certify full owner-state parity or permission to omit branch feedback.

An additional three-position controlled prescribed sequence [7,2,3] uses actual punctuation ID7 "." as the first token. Same exact prescribed prefix in both arms, only native FO+SON commit vs omitted. Native FO one-time boundary marker is consumed exactly once, actual count difference −1 (omitted) at subsequent positions1/2. Position0 is exact across the pair; score L2 differences at positions1/2 are:

| Anchor | Position1 | Position2 | Changed final sources at position1 |
|---|---:|---:|---:|
| seed19 | .0087834 | .00363285 | 1 |
| seed73 | .00000178569 | .000000861275 | 0 |
| seed4 | .0117370 | .00533025 | 1 |

A real native branch-commit boundary can be physically observable despite an identical token prefix. This is not evidence that every SON/FO interaction drives a substantial score difference, or that removing one method is safe; the two updates are changed together in this diagnostic, so the precise mechanistic attribution between them requires separate controlled interventions. No core edit proposed.

## 4. Correctly distinguish termination from no physical decision

An explicit control searched untrained fixture seeds0–4 for immediate native learned EOS (first qualifying seed4, chosen to exercise this branch; not a prevalence statistic). It naturally selects EOS ID31, raw rank1, raw logit .19289444, relative margin over strongest non-EOS +.0228003 and absolute raw softmax probability .03804106 versus uniform 1/32=.03125. Native result is `learned_eos` with one committed EOS decision, no continued content. A modest probability can rank first; a large absolute EOS probability is not required for early termination. Both off-policy alternative content arms at this same anchor explicitly mark that EOS would have stopped the actual onset.

A separately quiet fixture (capacitance1e6, FF strength0) genuinely produces no fresh event. Native finish is `no_mesh_event`, selected decisions empty, and EOS/content/target ranks and EOS probability unavailable rather than bogus uniform-vocabulary predictions. Identical matched evaluation stops at the eventless position. Neither control alters production masks or charges an optimizer with missing events.

## 5. What the next trainer audit should log on exact G3

Before scaling, measure full event/provenance receipt at the same exact G3 checkpoint, with explicit policy and prepared-state identity, target-aware content rank/margins independent of EOS, and actual raw all-vocabulary generation outcomes. Compare (i) native free path, (ii) exact matched prefix including production branch commit, (iii) prescribed alternative valid/invalid content and matched continuation, retaining full previous prefix history. Observe role/affector channels, physical destination and spike changes, ATP/ADO, FO/SON state, and recovery residual at every position; eventless/unavailable positions must remain separate denominators. For candidate intervention, frozen-suffix replay cannot stand in for native future trajectory. A change to a first-token rank should be accepted only if it improves held-out useful content and subsequent free-prefix recovery while satisfying same-owner identity, live retention, and warmup constraints. This offline experiment changes no mechanism and gives no scientific permission to begin large-scale training.

## 6. Final measured state and evidence receipt

Full JSON SHA256 `1371775ee29dbda1008c8bfb8d153519136d186ac9fcbd492b90b194f58df351`; **586 actual physical ticks** from measured counters (220+220+124 eventful studies including both free observer passes and exact matched/path controls; 22 quiet-control ticks; preliminary natural EOS fixture selection scan excluded). Exact original owner state rollback and exact prepared anchor restoration for every replay verified. The final rerun added independent end-state receipts (per-zone somatic/apical voltages and ALIF theta, ATP/ADO, SON self-thought vector). All 11 eventful production-aligned matched positions are **exact on these measured live state vectors**, not merely on scores.

After the final prescribed common suffix, the alternative-prefix branches' measured end-state distances still differ:

| Anchor | Soma mV vector L2 | Apical mV vector L2 | ALIF theta L2 | ATP vector L2 | ADO vector L2 | SON thought L2 |
|---|---:|---:|---:|---:|---:|---:|
| 19 | .230652 | 2.833890 | .094825 | 1.54e-5 | 2.98e-5 | .267081 |
| 73 | 177.248732 | 3.682581 | 1.939499 | .004535 | .008839 | .243363 |
| 4 | 25.725338 | 20.134754 | 5.531858 | .004702 | .009090 | .245699 |

These are vector norms (not per-neuron deviations); state units differ and must not be aggregated into one uncalibrated scalar. The seed73 large somatic divergence, despite raw token argmax sameness, is concrete warning against accepting token agreement alone. Prior exact transaction result is different from the within-trajectory residual: all physical branches were discarded cleanly, and none was a live slot release.

Final selected regression gate: **34 passed** (133.27 s, concurrent JSON evidence run). Four new tests include the two full native main anchors, separate natural EOS/silent actual controls, and independent stable rank tie/abstention oracle; existing native generation protocol seam and EOS/sequence contracts also pass. Production source unchanged.
