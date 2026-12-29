# CAM CXXIII — factorial local feedback timing

**Default-off native research. No live solver, G3, CUDA, or release claim.**

## Question and design

CXXII showed that the exact delayed projector sum can preserve local margins
yet abolish subsequent physical answer-terminal events. The physical computation
depends on the current projector not only through forward logits, but also
through the local teaching transport W e. Separate the two mechanisms.

Preregistered matched factorial arms:

| Arm | Forward projector after first TRAIN event | Terminal local transpose |
|---|---|---|
| native | immediate native rank-one write | actual current W |
| feedback pair start | immediate native rank-one write | exact pair-start W |
| deferred | hold W until terminal settlement | actual held W |
| deferred virtual feedback | hold W until terminal settlement | isolated virtual immediate W |

For every arm, the terminal error e is the **actual current forward** native
full-vocabulary CE error. Virtual immediate W is formed from the first observed
rank-one native update only: V = W_start + eta0 x0 e0^T, with exact native FP32
SGD operation. V is never copied into the forward owner. A silent first event
has no virtual update; a silent terminal has no feedback event. This isolates
the choice of the transport matrix, not an intervention that fixes the entire
physiological trajectory. The subsequent local router, apical, Mesh and encoder
updates still execute in normal native order; they receive the selected actual
local transport, and can causally change future physical events.

Implemented `ziwago/research/cam_pair_feedback.py` with exact disposable
single-content TRAIN manifest/owner/physical receipt fences in
`cam_yoked_training.py` and a default-off hook at the existing local transpose
boundary in `ziwago/cortex/spiking_language.py`. No forward logits, inference
policy, error label, learning gate, clock, vocabulary or physical source is
replaced. See the [feedback alignment study](https://www.nature.com/articles/ncomms13276)
(Lillicrap et al., Nature Communications 2016) and
[e-prop](https://www.nature.com/articles/s41467-020-17236-y)
(Bellec et al., 2020) for prior evidence motivating separate feedback transport;
the CAM method is not either published algorithm.

Same native 4×256, two active zones, 40 actual final pairs, 80 position windows,
240 measured acquisition ticks per pilot/arm. Seeds 1613 alternate and 1637
standard are diagnostic historical fixtures; 1657 alternate is fresh. Fixed yoke,
full bank 54 fit rows/18 terminal identities, solver radius 2, margin .15,
terminal fraction .5, drift cap 1.5, held families never used for fit/admission.
Python 3.12.16 and Torch 2.16.0+cpu. The CXXII acquisition used 2.6.0; do not
claim bitwise cross-backend parity (1637 baseline full bank is different).
All same-process pilot/native projector and physical frame traces were exact.

## Native results

Runtime SHA `6b41aa38614ab1b96b9686386eccc39b49aecb0085ee0b4040844bd71628b7c9`.
Raw uncompressed SHA-256 `42cc6f7ba1135a13275252d82c7ad3b7c63160ea128cfd30788ee8d106545ab8`.
Twelve matched organisms and three pilots; 480 bound real record versions plus
120 pilot stores. 3,600 acquisition ticks including pilots, 862 actual matched
projector learning proposals plus 213 pilot events. 1,166 free native rollouts
including fit, 11,986 probe ticks (excludes acquisition).
The independent audit reconstructs all twelve final projectors and verified
actual native CE vectors, pair-start and virtual weight SHA, selected and
counterfactual native F32 transport vectors, per-event norms, exact source
frames, chronology, solver decisions and held outcomes.

| Seed | Native fit/T | Pair-start feedback fit/T | Deferred fit/T | Virtual feedback fit/T |
|---|---:|---:|---:|---:|
| 1613 | 54/18 | 54/18 | 0/0 | 43/17 |
| 1637 | 54/18 | 54/18 | 54/18 | 54/18 |
| 1657 | 54/18 | 54/18 | 54/18 | 54/18 |

The 1613 deferred arm actually produced **one** answer terminal event (key 3,
world B) but no answer family passed admission; virtual feedback preserved
that event, recovered 16 of the 17 lost physical answer-terminal identities,
and left one silent (key 5 B). No extra ticks and no invented EOS response.
Immediate forward / pair-start feedback also retains all 18. Other two seeds
already retain 18 across all arms; their results do not prove rescue on a new
failure case. Across three seeds actual physical answer-terminal availability
is 54, 54, 37, 53 respectively (out of 54 each).

The pair-start-only arm verifies 217 actual feedback events, 108 terminal
events, 98 actual changed terminal transports (all with prior content).
The virtual-only arm verifies 215 actual feedback events, 108 terminal
events, 99 changed terminal transports. The sum of measured transport
difference norms is 5.794435 and 4.795043 respectively. The first physical
frame divergence relative to native pilot is row index 2 for every treatment
arm and seed. Both forward and feedback timing can therefore affect later native
physical delivery. These are causal interventions within exact matched
owners, not proof of a unique upstream component; the feedback is distributed
to multiple natural local receivers.

TRAIN first-answer average margins across the 54 actual rows per arm:
native −1.586341, pair-start feedback −1.740610, deferred −1.575279,
virtual feedback −1.692696. No positive first-answer margin in any arm.
Average terminal margin on eventful answer rows: 2.146372, 2.417477,
2.163713, 2.268315. Virtual feedback improves physical terminal availability
in one seed while worsening mean onset deficit relative to unguarded deferred.
No language readiness claim.

Of 12 banks, seven certified infeasible and three unresolved under the fixed
solver iteration/radius; two incomplete arms rejected before fit. No W1
candidate admitted. Held learned free decisions: 0/144 supported exact answers,
0/72 valid halts, 216/216 immediate EOS. 86 actual eligible source retries
had genuine supported second cues; 0 completed correctly.

## Decision and next step

Local W e transport is a consequential causal lever for terminal event
availability, but neither keeping the pair-start matrix nor using a virtual
immediate matrix resolves representation/first-decision margin geometry.
Keep both explicitly experimental and do not activate. One tightly scoped
follow-up is to combine the previously certified guard on the actual delayed
joint update with virtual feedback while retaining the same norm and clock
budgets. Require matched timing-only, guarded-only and virtual-only controls,
then shift away from projector tuning if the result does not improve the
native coverage/first-margin/held frontier. Investigate event-provenanced local
receiver dynamics or memory/efficiency in the broader 10-hour program, rather
than increasing the decoder radius indiscriminately.

## Verification

Focused feedback/transaction/paired/position/yoke tests: 49 passed.
Exact curated CPU workflow selection plus CAM tests: 3,599 passed, 8 skipped,
15 subtests passed. NightLab: 1,006 passed. All on Torch 2.16.0 CPU.
Independent archive portability regression included in the test totals.
