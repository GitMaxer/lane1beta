# RFC-10 — Mission-Integrated Epistemic Foraging & Persistent Context Consolidation

**Status:** isolated research prototype, continuing RFC01–09. No native mesh,
trainer, Genesis, main, speech, or production topology changes. Uses synthetic
directed action graphs, supplied relations/immutable anchors and cue. The
learner receives only traversal feedback, not hidden graph or phase labels.

## Hypothesis

RFC09 showed that an explicit return constraint reduced stranding but could
also prevent useful exploration. Rather than consume all experience budget
after mission arrival, select among goal-directed geometric alternatives
during the mission. Preserve validated contexts under expert-bank pressure,
and calibrate exploration risk with actual outcomes rather than simulated
future trajectories. These remain experimental policies, not guaranteed gains.

## A. Mission-integrated acquisition

Search for two candidate paths with different first relations, reusing
RFC05–06 expansion, generation, potential and integration bounds. Both the
route-only control and acquisition policy pay for exactly this enumeration.
Only the first action is issued; every subsequent move requires fresh
feedback and replanning. Alternate path must have complete geometric
integration, <= one additional unknown edge, and cost no more than ordinary
candidate cost + 0.75. Default relative energy allowance is one unit
cumulatively across all deliberate switches (max four per mission). This is
a budget on **planned relative cost**, not a guarantee of actual total energy
or goal success. No additional allowance while expert abstains; no foraging
after within-world predictive suspension. Existing physical and computational
session caps remain hard limits.

For the first unknown action k=(source,relation), let c be its relation/feature
cell. Its value is

    D(c) = 1/sqrt(1 + historical contributing worlds(c))
    V(k) = D(c) / sqrt(1 + distinct visited actions in current world(c))
           * (1 + entropy(k) + disagreement(k) + min(1, leverage(k)))

Known actions score zero. This uses RFC08 ticket features, no second head or
feature pass; per-query visited scans and candidate scoring are reported
separately. Value is a novelty/uncertainty heuristic, not expected information
gain. Switch only if V(alternative) > V(base) + 0.05 and the additive marginal
failure estimate is <= baseline estimate + 0.10. No assumed independence.

## B. Persistent context consolidation

RFC09 already stores observed context fingerprints and runs independent
fresh-world balanced tournaments. A small explicit eviction hook preserves
the exact RFC09 LRU default. RFC10 subclass ranks nonseed contexts with at
least three qualified fingerprint updates by updates, observed cell count,
last use and ID. Protect at most K-2 of K expert slots; always retain seed and
one probation slot. On admission, evict least-recently-used nonprotected expert.
Track protected saves, confirmed expert evictions and observed recall.
The protected set can change; there is no unbounded archival head store.
Retention cannot change expert activation, fit split, evidence criteria or
drift suspension. Persistent means across worlds in the bounded learner,
not restored from disk. With capacity two there is no extra protected slot.
Deterministic tests explicitly force an old verified context vs recent trial;
synthetic replay may not produce enough real pressure to exercise protection.

## C. Prequential outcome geometry

Freeze a risk/coverage snapshot before each world's observations. Up to 48
recent observed world groups; one distinct non-conflicted action per key per
world, at most 4096 world identities, 8192 receipts per world. Refuse foreign,
replayed, unfinished or mismatched session feedback. A failure is an actual
blocked/redirected nominal action (or blocked available-only action). Bucket
by relation, target type, probability quartile and support flag. Each world
contributes its average residual to that bucket:

    e = mean_world[mean_receipts(y_failure - (1 - p))]
    q_failure = clip(1 - p + n_world/(n_world+8)*e, 0, 1)

Use raw scores until at least four distinct contributing prior worlds.
Compare prequential Brier raw vs corrected on the same actually visited
labels, including abstentions. This cannot establish full-world calibration:
observed actions are policy-selected. Calibration shapes only relative
foraging arbitration, not RFC09 expert promotion or model training.

Return-specific control: retain actual episode nonreturn indicator only
after observed mission arrival followed by accepted post-goal movement.
From >=4 previous explored worlds:

    risk_cap = max(0.40 * max_cap, max_cap - 1.5*max(0, nonreturn_rate - .15))

This is a feedback controller for the existing heuristic tour-risk threshold,
not a predicted probability that any particular tour returns. No non-explored
world is counted as a successful return. Report exploration and observed final
return jointly; lower nonreturn can simply mean less exploration.

## D. Paired experiment

Eight independent learners/strategies, identical worlds and tasks, budgets
24 actions/energy, <=12 optional postgoal actions; no future phase context.

| Mode | Goal path | Retention | Post-goal |
|---|---|---|---|
| passive | RFC09 | LRU | no |
| route_only | two candidates, ordinary rank | LRU | no |
| forage | two + deficit, raw risk | LRU | no |
| forage_calibrated | two + deficit, corrected risk | LRU | no |
| persistent_only | two, ordinary rank | protected | no |
| full | two + deficit, corrected risk | protected | no |
| return09 | RFC09 | LRU | RFC09 predictive return |
| return_calibrated | RFC09 | LRU | feedback-controlled threshold |

Chronological original/reversed/null/original-return/reversed-return; 48
worlds per phase, 3 new release seeds (521,577,619), 720 paired worlds / 5760
episodes. Pilot seed 479 is excluded from release. Hidden graph used solely
for generated task selection, physical feedback and external all-proposal
evaluator. Metrics: observed mission success, final goal, distinct action
labels per energy, cells, compute, actual Brier, coverage, return and context
retention. Release assertions check mechanism exercise and invariants,
not cherry-picked superiority. Negative results are valid scientific results.

Run:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/mission_audit.py --out rfc10-audit.json

