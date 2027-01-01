# Purple P57 — full-vocabulary other-rival credit with EOS-coefficient guard

**Detached mechanical component plus exact native archive audit; no native owner trained, no runtime/default/score override, release=false.**

## Actual teacher evidence, distinct from P54

P54 established that the paired rival margin can be positive while a third alternative wins the full vocabulary. Here we rejoined actual V17f [pinned archive](https://github.com/GitMaxer/lane1beta/blob/50f7642b8ca8b684d7ec0fff5fd993620686b342/experiments/knowledge_core_unification/blue_hmce_engineering/V17F_READ_PHASE_LOCALIZATION_RU.md) by (lesson,position): 576 actual native pair-credit/teacher, writer and physical records, all target/position/prefix and eventfulness joins exact; complete raw SHA and 6,873 archival lines verified. Eventless updates have zero applied W path. predicted_before_update identifies winner only, not a margin.

| Actual authorized native teacher phase | Positions | Eventless | Correct winner | Wrong EOS | Wrong non-EOS |
|---|---:|---:|---:|---:|---:|
| A ONSET | 192 | 11 | 98 | 47 | 36 |
| A STOP | 192 | 48 | 136 | 0 | 8 |
| B ONSET | 96 | 28 | 2 | 39 | 27 |
| B STOP | 96 | 65 | 31 | 0 | 0 |

B ONSET: 27/68 scored positions were not EOS failures, but wrong non-EOS content. These are native **teacher** pre-update winners, not free exact trajectories. Wrong non-EOS does not prove a specific third rival relative to a pair; the known winner is available, but full teacher score vector, actual teacher decoder_input feature vector and before/after W bytes are not retained in this donor. P52 writer direction hash/path likewise is not the vector itself. Therefore actual teacher CE/W direction and counterfactual margin effect are **unidentifiable**, and no such score vectors were synthesized from P54 free receipts.

## Candidate mechanics, explicitly synthetic

Exact pinned native spiking_language.py [source](https://github.com/GitMaxer/lane1beta/blob/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/ziwago/cortex/spiking_language.py), SHA256 42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8. Native learn consumes a legitimate eventful prediction, forms e=onehot(y)−softmax(logits), computes feedback from old W and invokes _update_projector with rank-one read×error and native gain. We call that **actual** writer function in an isolated torch2.6.0 CPU fixture, dense vocabulary 50,257 and synthetic D=8, SGD no decay. This is not a full native learn() or physiology test.

Proposed W-only local contrast: choose strongest other rival r across full vocabulary excluding y and EOS, from the authorized teacher forward only. Teacher is synthetic here; receipt checks exact W/read/logits SHA, current recomputed forward, eventful, position=0, authority, one-shot ID, rejects STOP and replay. No inference-time path. Candidate only eligible if current non-EOS rival beats target and gradient coefficients improve target-vs-rival without worsening target-vs-EOS. No held outcomes used by candidate.

Mathematically, normalize CE direction u=e/||e||, v=(onehot(y)−onehot(EOS))/sqrt(2). Decompose u=αv+ρp with p orthogonal to v. Project desired contrast q=onehot(y)−onehot(r) onto tangent orthogonal to v,p and normalize to z. Rotate on the fixed EOS latitude αv+ρ(cos(.35)p+sin(.35)z), scaled back to ||e||. Hence exact ideal target-vs-EOS coefficient remains equal to CE, while non-EOS contrast can improve. Sham uses an unrelated fixed zero-sum tangent orthogonal to both v,p on same latitude and norm-angle; chosen without outcomes. Degenerate conditions refuse. All prospective causal use must preserve complete actual eventful teacher receipt, live source authority, actual original read and native old-W physiology for all non-W channels; this detached fixture does not establish those.

To isolate retention at fixed D, protect two independent synthetic old read anchors by removing their orthonormal span from **W-only update feature**; rescale residual norm to stock (no projection of actual physical forward, no inference-time scoring change). Controls: unprojected CE stock, protected CE, protected candidate, protected angle sham. Same scheduled .075 gain, same requested norm, measured actual rounded W delta; current and independent held fixture read evaluated against all 50,257 columns. This is a fixed fixture, not evidence that real held old anchors ever span exactly known old states.

## Measured result

| Synthetic fixture | Protected CE target-other | Candidate | Matched sham | Protected CE/candidate target-EOS | Protected CE/candidate global margin |
|---|---:|---:|---:|---:|---:|
| Other beats target, EOS already below | −.18087 | −.17036 | −.18338 | .25559/.25559 | −.18087/−.17036 |
| EOS and other beat target | −.16121 | −.15117 | −.16355 | −.29984/−.29984 | −.29984/−.29984 |
| Two near-tied other competitors | −.14138 | −.13034 | −.14381 | .05700/.05700 | −.14138/−.13874 |
| Already correct (gate refuses) | .25553 | .26694 | .25324 | .26547/.26547 | .25553/.26547 |

The three eligible synthetic cases improve margin against chosen rival, without sacrificing EOS coefficient vs protected CE, while held new fixture margins against that rival also improve. **No one of the three erroneous cases becomes correct after the local step.** EOS remains the global bottleneck in case2; third alternative becomes bottleneck in case3. This is evidence against treating chosen-rival gains as an outcome. Already-correct row only demonstrates mechanical counterfactual; admission refuses. Protected old-anchor scores byte-identical across full vocabulary (max drift0); unprotected old score drift .01344–.01361. Relative measured FP32 W delta norm spread ≤4.28e−6; effective angle differs from .35 latitude rotation exactly as geometry predicts and matched candidate/sham checked in float64. Full results MECHANICAL.json.

## Decision and next native test

Keep experimental only. Existing native CE is strong; new direction not a proof of learning. Prospective native mechanism needs actual eventful teacher read, full score bytes, W old/current, optimizer and source/lease authorization, one-use native forward provenance at the real writer seam and same local gain. Compare CE/protected CE/protected constrained tangent/same-angle sham at actual matched rounded W dose, plus no intervention on genuine STOP, successful first response and denied source. For each lawful teacher control log target, strongest other, EOS and changing global competitor; verify preservation of old acquired outputs on independent state/control and held exact content + genuine learned EOS. Measure other physiology separately; don't redirect all physiological/apical credit based on this W-only detachment. Recompute target/rival/EOS at each actual chronological teacher step only; no direct logits or output manipulation. If candidate improves local margin but global or old retention fails, reject.

## Reproduce

Exact donor V17f assembled according to original report. No raw file published here.

    python -B audit_v17f.py /path/to/V17f.raw.jsonl.gz --out TEACHER_AUDIT.replay.json
    cmp TEACHER_AUDIT.json TEACHER_AUDIT.replay.json

Native repo + CPU torch dependencies on PYTHONPATH; 1 thread recommended.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest -v test_mechanics
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B mechanics.py > MECHANICAL.replay.json

7/7 unit tests pass; byte-identical teacher audit replay. The first mechanical unit test exposed an FP32 acos telemetry precision issue (5.96e-6 difference near tolerance); computing angle from existing FP32 error vectors with float64 arithmetic fixed telemetry, with no changed candidate or dose. No hidden threshold tuning.
