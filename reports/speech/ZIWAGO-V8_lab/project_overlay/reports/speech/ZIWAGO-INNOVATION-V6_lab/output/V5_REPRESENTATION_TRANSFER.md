# V5 historical representation-transfer diagnostic

**Status: PASS_HISTORICAL_DIAGNOSTIC; not a V6 forward result and not generation.** The analysis reads only three hash-verified saved V5 TRAIN captures (slots 002/004/006, seeds 20264000–20264002), their teacher-forced features, and TRAIN labels. `paired_fit.read_job()` validates capture provenance and that targets were not supplied to forward. Every readout fit is leave-one-family-out; the held-out family is used only for scoring. No organism was instantiated and Torch was not imported.

## Key correction to terminology

The archived capture protocol deliberately stored an all-zero initial SLL projector to collect features before the offline fit. In all three traces the actual initial `W` has shape 516×6, Frobenius norm 0, maximum absolute entry 0, and a 100% zero fraction. The stored span-logits are also exactly zero; independently recomputing `X @ W` matches them with maximum absolute error 0. Thus the archived `Native` result in `paired_fit.cv` is **not the original frozen SLL W**: it is a TRAIN-only ridge refit with `lambda=0.001`. Do not interpret frozen-zero-W top-1 as an organism baseline.

## What the real saved features say

On the three supported seeds, the leave-one-family-out TRAIN-only ridge probe reproduces 14/36 first-token hits (14/34 among fresh first positions), 10/36 verb hits, and 3/36 joint first+verb hits. By seed, first/verb/joint counts are 5/5/2, 5/4/1, and 4/1/0 out of 12 queries; first fresh coverage is 10, 12, and 12. This is a reproducible but weak readout result, not free-run acquisition.

Matched within-family contrasts retain signal in the 516-D features. For subject pairs at position 0, 17/18 pairs have common-fresh features and all 17 have nonzero feature differences; median feature L2 by seed is 0.8963, 0.4866, 0.8827. For verb pairs at position 1 under the same correct subject prefix, all 18/18 pairs have common-fresh, nonzero differences; median L2 is 0.7014, 0.5955, 0.5637. Therefore this archive does not support “the feature vector contains no subject/action distinction.”

However, transferring the linear decision direction to a wholly held-out family is inconsistent. For the train-only probe, the oriented target-vs-alternative margin increases in 10/17 common-fresh subject contrasts (1/5, 3/6, 6/6 by seed) and 9/18 verb contrasts (4/6, 4/6, 1/6). This aligns with the low 3/36 joint score: there is pairwise information in X, but its cross-family readout direction is not stable enough to support reliable composition.

## Limits and implication for V6

These are three old seeds, repeated variants of a small historical corpus, with teacher-forced positions. The trace's all-zero initial W is expected by the feature-capture contract; it says nothing about a trained production projector. The probe is trained on other TRAIN families only, but the result is still a small-family diagnostic. The correct V6 question remains whether paired regularization improves cross-family readout on the new registered TRAIN captures and then survives free generation. The TDR bank in the clean V6 no-checkpoint fixture is enabled but empty, so this diagnostic also cannot establish learned episodic retrieval.

## Reproduction

From the project root, run:

```powershell
python tools/limited_run.py --ram-pct 13 --cpu-pct 30 --log reports/speech/ZIWAGO-INNOVATION-V6_lab/output/v5_representation_transfer_limited_v3_retry1.log -- python reports/speech/ZIWAGO-INNOVATION-V6_lab/output/audit_v5_representation_transfer.py
```

Peak memory: 0.81 GB under the recorded 2.22 GB process cap; elapsed about 0.2 min. Output: `v5_representation_transfer_v3.json`, SHA-256 `66a2a404d5df357949dd59a51ac79da97c814b79c24c181497e312b8e1051431`. Source SHA-256 `446f5efb79ba556525c0d84f4a5832e5e276786373cfd4244aaaf1e5e15c2b9c`; `paired_fit.py` SHA-256 `7942a6de5deb9adb93a80d5239432fe6a39cfa08249a7662aa8423b44dbdeeb2`.
## Additional geometry check — cross-family contrast directions

A second pass on the same captured teacher features estimates 2×2 subject and verb main-effect vectors from only pairs where both compared positions are fresh. The three family-level vectors per seed are nearly orthogonal on average: mean pairwise cosine for the subject effect is −0.123, +0.059, +0.235 across seeds; for the verb effect it is +0.071, +0.087, −0.100. Only 1/3, 2/3, and 3/3 subject-family vector pairs are positively aligned; for verbs the counts are 3/3, 3/3, and 1/3. Within-family verb×subject interaction norms are 1.36–2.28 times the averaged verb main-effect norm where supported. This is compatible with context-dependent, family-specific feature geometry and helps explain why an OOF linear readout transfers inconsistently; it is not proof of a causal biological defect.

The full vectors, per-family fresh-pair support, and exact cosine matrices are in `v5_representation_transfer_v4.json` (SHA-256 `8bfd0a3825d7378750f3777c5c5540081d8638796f88f06ec8d90cfa5683637a`). The measurement is small-sample and teacher-forced; keep it historical and exploratory.
