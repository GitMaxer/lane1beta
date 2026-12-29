# CAM CXXII — transactional pair projector credit

**Research only; default off. No G3, CUDA, release, or live assimilation admission.**

## Preregistered question

Can holding the first projector write until the actual terminal receipt avoid the
downstream physical-event loss seen after position weighting and immediate paired
guarding? Compare ordinary native SGD, delayed unguarded sum, and delayed guarded
sum. Native Flat 4×256, two active zones; same exact owner within each seed,
same immutable TRAIN manifest and measured exposure schedule from the native pilot.
Historical alternate-label seeds 1613 and 1597, fresh standard seed 1637.
Each arm uses 40 single-content final TRAIN pairs, 80 position windows,
240 measured training ticks; fixed solver radius 2, margin .15, terminal fraction
.5 and drift cap 1.5. Held keys 6–7 do not participate in candidate admission.

## Mechanism

Implemented in `ziwago/research/cam_transactional_pair_credit.py`, admitted
only by exact disposable yoked scope. At first event, store the actual native
rank-one local proposal without changing W. At terminal receipt, check the exact
pair-start digest, accumulate only observed gradients on that W, and settle once.
A silent terminal flushes witnessed content alone; an empty pair writes nothing.
The local transpose, router, apical, Mesh and encoder plasticity still execute
in normal native order using the actual current readout error. Thus this is a
timing + consequent feedback intervention, not an isolated fixed-trajectory
projector-only counterfactual. There is no forced EOS, added tick, or fabricated
terminal gradient.

`D = eta0 x0 e0^T + eta1 x1 e1^T` (omit an unobserved event).
For guarded mode, cyclically project D in FP64 for 12 passes onto the homogeneous
halfspaces protecting the first content-versus-EOS gap and the actual terminal's
worst rival at pair-start W. Then bound the scalar using all rival gaps of the
current terminal and positive historical terminal floors, cap movement by the
sum of the original proposal norms, and verify rounded FP32 values. A backtrack
may settle with zero numerical movement. A first-event receipt always attests
zero applied movement; the terminal transaction receipt records the actual
write separately from the native eventful learning count.

The inspiration is delayed local eligibility/learning signal separation
([Bellec et al., Nature Communications 2020](https://www.nature.com/articles/s41467-020-17236-y)),
conflict projection ([Yu et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)),
and retention constraints ([Lopez-Paz and Ranzato, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html)).
This is not a reproduction of e-prop, PCGrad, or GEM.

## Actual independent audit

Frozen runtime source:
`f611e19d2f48fc9bc792d2b5b478cf6fa72aac28c6e897a82f4a65c45823fe17`.
Raw uncompressed SHA-256:
`662c329a3939ebdfa3fc78cf9abb8f82d8b2fd9d87d9849274ada5725062e337`.
All three pilot/native arm W values and actual cortical frame hashes matched
exactly. Nine matched owners, 360 actual bound records plus 120 pilot
stores, 2,880 acquisition ticks including pilots. A total of 636 actual
matched native eventful proposals, 214 additional pilot events; 870 native free
rollouts including TRAIN fit probes and 8,934 probe ticks excluding acquisition.
`tools/probes/cam_transactional_pair_credit_audit.py` independently reconstructed
every final projector bitwise, checked actual softmax errors at pair-start W,
all ordered stage/commit SHA transitions, bounded proposals, native tick records,
source chronology, candidate decisions and held outcomes.

| Seed | Native fit/terminal | Deferred fit/terminal | Guarded fit/terminal |
|---|---:|---:|---:|
| 1613 | 54 / 18 | 0 / 0 | 33 / 12 |
| 1597 | 54 / 18 | 54 / 18 | 54 / 18 |
| 1637 | 40 / 13 | 54 / 18 | 54 / 18 |

Note fit bank is an admission result, not a count of physical eventful rows.
For 1613 unguarded, one answer terminal actually responded but no answer key
completed its required family. Guard retains six fewer original natural EOS
identities; unguarded retains no complete answer family. Fresh 1637 restored
five additional terminal identities in both modes. The strict *same full
comparable bank* gate rejected those arms because the native reference bank
itself was incomplete. No candidate was fitted on those arms. Four full-bank
certificates were infeasible (1613 native; 1597 three arms); five others rejected
before fit. No W1 candidate admitted or evaluated on held.

| Transaction result | Deferred | Guarded |
|---|---:|---:|
| Observed events staged | 212 | 210 |
| Settlements | 120 | 120 |
| Paired actual events | 96 | 95 |
| Content-only / terminal-only / empty | 15 / 5 / 4 | 13 / 7 / 5 |
| Nonzero writes | 116 | 115 |
| First-gap losses | 0 / 111 | 0 / 108 |
| Mean first-gap change | +0.633054 | +0.534115 |
| Current EOS gap losses | 20 / 101 | 0 / 102 |
| Admitted historical natural EOS floors | 0 | 101 |
| Historical row checks (all rivals per row) | 0 | 2,091 |

Physical frame divergence from matched native pilot first appears at training
position index 2 for each deferred arm, despite exactly matched clock windows.
Mean TRAIN conditional answer-first margin (not free answer accuracy)
native −1.627716, deferred −1.619029, guarded −1.799847; guarded deficit worsens.
No positive answer-first rows under any arm (0/54 each). Across all nine matched
arms, learned free outcomes: 0/108 supported exact answers, 0/54 valid halts,
162/162 immediate EOS; 60 genuine eligible phase-aligned retries and 0 correct.
This is a useful negative: a locally non-decreasing content margin and certified
terminal floor do not imply physical event retention or meaningful native speech.

## Environment and engineering boundary

The cloud environment was re-provisioned, using Python 3.12.16 and
Torch 2.6.0+cpu. The same-seed historical 1597 W0 from Phase CXIX is **not**
bitwise identical; its window/tick budget is identical. Cross-phase comparisons
are descriptive only; same-process pilot/arm/native comparisons are exact.
Old audits still require historical W0 bitwise equality by default. CXXII alone
records the historical mismatch instead of asserting cross-backend numerical parity.
The initial engineering run aborted before a complete cohort because an FP64
affine precheck could disagree with the authoritative rounded FP32 floor.
The check was corrected to consult FP32 historical floors and clamp FP64 slack;
all three actual cohorts restarted on the frozen final runtime source.
No earlier incomplete result is included in the audited counts.

## Decision and next research

Do not activate delayed credit. The effect on event availability is
seed-dependent: catastrophic on 1613, restored on 1637, unchanged in admission
on 1597. Stronger local constraints alone are not the most promising next
intervention. A useful next experiment is exact paired feedback isolation:
ordinary immediate projector with pair-start feedback matrix only at the
actual EOS error; compare to the timing-only and fully delayed feedback arms.
This tests whether the actual local transpose transport (rather than the
forward numerical write alone) drives later event loss with no extra ticks.
A second issue is the overly restrictive equal-bank comparison when an incomplete
reference bank acquires a full new TRAIN family. A separately preregistered
strict **superset** admission may allow a 54-row/18-terminal arm without deleting
any original identities, retaining all original margin floors and the same
radius. It must not be retroactively qualified on this archived held set.

All artifacts are research evidence, not release claims.

## Verification

- Focused transactional/paired/position/yoked suites: 41 passed.
- Curated CPU workflow list plus all CAM tests, Torch 2.6.0 CPU:
  3,582 passed, 8 skipped, 15 subtests passed; 9 failures.
  All nine exact failure nodes and short failure summaries independently
  reproduced on a disposable detached copy of the exact parent 4a00a34.
  These were two static checkpoint metadata preflight tests, one scaled
  archived max-min check, three archived staged-source and three archived
  symmetric-pending checks; no new CXXII failure.
- NightLab: 1,006 passed on Torch 2.6.0 CPU.
- Upgraded the cloud environment to Torch 2.16.0+cpu (the prior phase's version).
  All nine previously failing nodes plus all ten CXXII tests passed (19/19).
  This is a targeted rerun, not a second claimed full CPU pass. The archived
  CXXII independent audit portable mode passes on both versions.
