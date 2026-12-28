# CAM Phase XXIV — Bounded tagged cortical replay under native sleep resource constraints

**Experimental disposable scope, no release authorization.** Parent 278f2d85727b9ec3d2f39ecb892033d54a1714ba. XXIII showed phase SCCO naturally wakes 3/3 after 3000 physical ticks yet admits zero separate tagged cortical replay events. Here actual captured replay queue is re-admitted in explicitly bounded research modes while retaining phase-mode actuation, native interval, selected queue owner, native cue and local tagged capture. Hippocampal SWR remains explicit provenance-only chronological selection. No new data, hidden target, synthetic ticks, forced sleep/wake or modified ATP integration after onset. The actual existing cortical tags are not re-attested as language event addresses: native locators may be legacy/missing.

## Scientific rationale

- [Energy-aware spike budgeting for continual SNN learning (2026)](https://iopscience.iop.org/article/10.1088/2634-4386/ae8627): resource/accuracy tradeoff with explicit control, not hardware energy measurements here.
- [Gradient-guided epsilon constraint, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/b3c2854d9e94282a373d8fa58b567b27-Abstract-Conference.html): prioritize constraints where stability fails. No global gradient method adopted.
- [The synaptic tag as an emergent biophysical state (2026)](https://www.nature.com/articles/s42003-026-11370-x): distinction between tagged biochemical eligibility and subsequent capture; modeling result, no direct claim that simulated native tags have these molecular dynamics.
- [Burst firing creates an attractor in synaptic weight dynamics (2026)](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014001): context-dependent selective consolidation; no claim that our event count measures actual biological burst attractors.
- [Google Language Models Need Sleep (2026 preprint)](https://arxiv.org/abs/2606.03979): distinction between fragile and stable memory plus selective rehearsal, adapted to actual existing local synaptic capture only.

## Model / admission

With native ATP dynamics from XXIII, `F(A,L,t)=r/(r+bL)+(A-r/(r+bL))*exp(-(r+bL)t)`. For each measured zone (i), from actual current ATP (A_i), already applied past effective load (L_i), remaining minimal NREM plus REM horizon (H), stress scenario (s=min(16,H)):
```
L* = r(1/A_wake-1)/b
Ahat_i = F(F(A_i,max(1.5,L_i), s), max(L*,L_i), H-s)
admit = count < 8 AND min(A_i) >= A_wake+.01 AND min(Ahat_i) >= A_wake+.01
```
This is a finite **conditional scenario**, not a verified bound on future load or formal survival guarantee. Forecasting uses ONLY current chemical state and previous native measured load, and the unchanged native physiological durations. An admitted native replay must still satisfy native phase, actual queue, interval, learning and writer admission; budget increments only on successful observed real consumption and matching native counter. Explicit fixed mode shares the same eight-event cap without forecasting conditions; native gate arm remains unchanged. Scope validates source and exact initial snapshot, CPU, finite physical parameters and owner identity. Default unscoped code returns unchanged native decision without extra writes.

Fixture: three seeds, same explicit Phase XXI/XXIII trajectory training; six matched combinations per seed (two conditions × native gate/fixed/forecast). Normal uses actual posttraining ATP; low is explicit controlled ATP=.85 from request onset. Shared declared Ado .7, process-S .6, ACh .41. Real one-tick native sleep calls, maximum 4096 turns or natural wake. Exact same physical cue/queue and actual native priority, no additional replay for predicted performance. Actual cortical tag count and applied transfer reported separately. Whole-per-step ATP equation independently cross-checked. Wake evaluation only if native awake, identical pre-sleep anchored seen and reserve cases, no target enters forward.

## Outcomes

| Starting ATP | Arm | Native wake | Actual tagged ticks | Matching synapses | Applied transfer L1 | Mean ATP at wake | Common onset NLL change |
|---|---|---:|---:|---:|---:|---:|---:|
| normal | native gate | 3/3 | 0 | 0 | 0 | .823474 | +.002551 |
| normal | fixed 8 | 3/3 | 24 | 1494 | .279064 | .821035 | +.003759 |
| normal | forecast | 3/3 | 24 | 1494 | .279064 | .821133 | +.000217 |
| low .85 | native gate | 3/3 | 0 | 0 | 0 | .805760 | +.002876 |
| low .85 | fixed 8 | 3/3 | 24 | 1494 | .279064 | .803185 | +.008463 |
| low .85 | forecast | 3/3 | 24 | 1494 | .279064 | .805193 | +.001553 |

54,000 actual Life ticks (18×3000), 18/18 natural wake, 216 awake free-generation cases; all output/finish match corresponding pre-sleep state, **zero correct completions before or after**. Forecast over all six trials restores 48 actual tagged cortical replay ticks plus 2988 matching synapse events and .558129 L1 actual applied capture, vs native gate zero, with no delay in physiological waking in this tiny challenge. Fixed provides the same actual coverage/capture count. All active selection arms execute three attested CA3 transitions per seed per condition through the separate SWR mechanism. In the low challenge fixed first replay at tick 1 after onset; forecast defers to +377/378, preserving equal eight admitted events with 40-tick native spacing. Normal forecast first +1/+2/+3. Forecast declines 1130 prebudget ready decisions in low case (distinct reconsiderations, not events or unique rejected episodes) and three in normal case. It is not a guaranteed safe bound: realized wake ATP in two low seeds is below scenario target .81 despite scenario minimum admitted projection .81000008; native wake threshold .8 still met. Slightly higher mean low wake ATP and lower NLL delta than fixed on these three seeds does not establish generalization or semantic retention. No hardware energy or computational savings claim.

Exact per-tick ATP model audit error ≤1.11e-16. Normal unscoped native SCCO gate matches XXIII **all 3000 physical rows per seed and observed wake output and first NLL** (3/3). Independent reconstructed scope receipts compare actual queue decrement, actual observed replay tick, matching synapses, admitted forecast and event cap. Native locators remain legacy_or_missing; event provenance and future calibrated forecast error remain unresolved.

## Artifacts
- `cam_phase24_tagged_budget_2026-12-28.json.gz`: lossless raw traces; `cam_phase24_tagged_budget_audit_2026-12-28.json`: independent audit.
- Runtime source SHA256 `8ace0b6b342e9a79df1e093df21b475982b85c85b54de3793ec24a74af6f939b`.
- Reproduce `python -m tools.probes.cam_native_phase24 --out /tmp/phase24.json.gz`, audit with `python -m tools.probes.cam_phase24_audit --inputs /tmp/phase24.json.gz --parent <phase23-raw> --out /tmp/phase24audit.json --merged /tmp/phase24merged.json.gz`.
- CPU contract suite + CAM **3248 passed, 8 skipped, 15 subtests passed** (250.81 s); NightLab/native generation seam **1007 passed** (76.52 s), overlapping groups.
