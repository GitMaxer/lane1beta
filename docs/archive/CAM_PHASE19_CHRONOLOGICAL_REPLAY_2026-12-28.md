# CAM Phase XIX — native chronological SWR and coverage/observed-need priority

**Experimental isolated native Hippocampus study.** The source episode
traces are synthetic caller-attested chronology, not physical Life ticks
or a G3 checkpoint. The actual native sleep gate, SWR execution and
CA3 sequence synaptic update execute. No new REM, language learner,
cortical write model, global neurochemistry/ATP controller or main change.

## A. Stable resident identities and valid windows

The current native SWR selects a seed with probabilities based on actual
stored error, uncertainty and alternating fresh/old cohort. It then
chooses a contiguous **storage-index** window; provenance-only
transition gating blocks inconsistent adjacent records. Thus
interleaved storage may block every transition even if true
resident predecessor/successor chains exist.

Build directed chains using actual resident chronology
(source SHA, trajectory ID, step, tick, observed previous tick).
Admit exactly the existing native provenance-adjacent predicate:
unique records, consistent lineage, consecutive declared steps and
exact earlier tick link; contradictory or missing lineage never
makes a synthetic edge. Each record belongs to a maximal certified
component (unknown/ambiguous singleton remains singleton).
For the same actual seed, choose a native forward/reverse window
within that component, clipped to k or length of component.
Auto direction applies the original bank error threshold and
chain-relative seed location. This is the actual live version of the
earlier detached chronology candidate; the native sequence writing rule,
sleep gate and callback order remain intact.

The optional disposable scope pins the actual episode bank digest,
requires provenance-only learning, CPU owner, bounded episode count
and explicit policy. With no scope, native probabilities, RNG draw,
storage window and policy behavior unchanged.

## B. Adaptive native seed distribution

For each candidate seed j, let W_j be its proven chronological
window; C_i is the count of previously selected episode i within
this scoped replay session. Define coverage
c_j = average_{i in W_j} C_i. Native seed mass p_j is unchanged in
chronological-only mode. Balanced mode assigns

```
p'_j ∝ p_j / (1 + c_j).
```

For utility mode calculate the mean actual current native
CA3 next-pattern bit mismatch on the attested forward transitions
in W_j, using observed earlier and later resident TRAIN CA3
patterns. Let n_j be this mean (0 for a singleton). Then

```
p'_j ∝ p_j [0.25 + 0.75 n_j] / (1 + c_j).
```

This is observed resident **prediction need**, not a proven gain or
a held-out target. Each new decision recomputes mismatch from the
actual current w_ca3_seq, and updates coverage only when a seed's
window actually executes. One native multinomial draw per call.
No synthesized event, zeroing of unknown utility interpreted as
known transition, target injection into inference, or extra sleep
call. Singleton cannot produce a transition; its zero need is
defined for zero eligible edges, not a learned unknown score.

Native sleep gate requires adenosine above threshold, ACh below
threshold and a real callback connection. In this **isolated**
study callback is an observation sink recording actual EC/gain
receipts; it does not pretend to be a learning cortex. REM disabled
to isolate actual native SWR sequence learning.
For each attested forward edge, the native sequence update

```
W_seq <- clamp(W_seq + .03 * outer(CA3_later, CA3_earlier) / max(1,sum(CA3_later)),
               -1, 1)
```

clears the update diagonal as in the actual native implementation.
Reverse replay uses the same forward edge orientation. Independently
rebuild the expected actual source-dtype sequence update from only
the proved replay transitions at every call and check exact equality.
Other native CA3 weight digests, episode bank and physical tick
remain unchanged. Gate-closed trial also checked with zero writes.
Receiver callback/event counts, actual accepted transitions and
cycle counts are reported independently; no ATP or global time claim.

## C. Matched synthetic resident study

Six independently generated four-step synthetic TRAIN trajectories,
balanced sparse CA3 vectors (8 active of 64), three seeds 17/31/53.
Actual store_episode creates the resident bank with exact synthetic
chronology and native priority error tags; three old/three fresh
cohorts and two intentionally low-priority trajectories. Two storage
arrangements of the same logical observations: interleaved by step,
or contiguous by trajectory. Within each order/seed the bank digest
is identical across four native arms: native strict provenance,
chronological, balanced chronological, utility chronological.
Each has 12 real native sleep-cycle calls and 4 actual replay episodes
per cycle (48 episodes; same exposure, not same actual useful edges).
Priorities respect recorded native mass and cohort interleaving.
A synthetic trajectory stamp is explicitly not a measured physical
Life tick. Assess the actual learned ca3_predict_next on resident
observed transitions and distinct corrupted input variants (two
active/off swaps), not unseen semantic sequence acquisition.

```sh
python -m tools.probes.cam_native_phase19 --out phase19.json
python -m tools.probes.cam_chronological_replay_audit phase19.json --out replay-audit.json
python -m pytest -q tests/test_cam_chronological_replay.py
```

## D. Native results

Source `9c6f18e6ffc1c57d4b844b16b3de57dfa6a4f4c3543c354364536226a6b324e9`.
24 native seed/order/arm studies, 288 actual SWR sleep cycles, 1,152
episode callback receipts; 728 actual attested transitions written,
each sequence delta reproduced exactly by independent replay arithmetic.
Physical Life ticks advanced: zero. On 24/24 initial low-adenosine
gate checks no replay or sequence change. All matched episode budgets
and untouched CA3/episode bank hashes checked.

| Storage | Arm | Actual replay events | Proved transitions | Unique edges per seed (max 18) | Clean next-pattern F1 | Noisy F1 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Interleaved | Native strict | 144 | 0 | 0/0/0 | .0000 | .0000 |
| Interleaved | Chronological | 144 | 108 | 9/15/12 | .4097 | .3988 |
| Interleaved | Balanced | 144 | 108 | 15/18/15 | .4802 | .4602 |
| Interleaved | Utility | 144 | 108 | 18/18/15 | .5060 | .4786 |
| Contiguous | Native strict | 144 | 80 | 11/12/12 | .4405 | .4026 |
| Contiguous | Chronological | 144 | 108 | 15/15/18 | .5029 | .4753 |
| Contiguous | Balanced | 144 | 108 | 18/18/18 | .5206 | .4945 |
| Contiguous | Utility | 144 | 108 | 18/18/18 | .5241 | .4891 |

All before-trained F1 is zero (initial native sequence matrix zero).
One exact clean next-pattern recall in native contiguous (1/54);
all other clean and all noisy counts are zero. No generalized exact
recall established; sparse bit accuracy alone is misleading. Chronological replay removes the storage-order
provenance bottleneck at a fixed episode budget. Both coverage and need
improve unique attested edge visitation; utility is not uniformly
superior, and balanced is better for noisy contiguous F1.
In interleaved data, low-priority family edge visit counts improve
from 0/9/6 (chronological) to 6/9/9 (balanced) or 6/6/9 (utility),
and rare clean F1 from .3444 to .4394 or .4255.
These are learning on resident sequences, not general language,
external memory acquisition or measured computational savings.
Independent audit regenerated the exact synthetic bank from each seed,
recomputed native seed probabilities, observed prediction need,
coverage and sequence updates, and reproduced all 24 after scores.

[Raw evidence](cam_phase19_chronological_replay_2026-12-28.json.gz),
decompressed SHA256 `caaf49e5afa99221495bc3227f09ef596c37aa8cf3c934bc70bfdf84d9a02b08`.
[Receipt recheck](cam_phase19_chronological_replay_audit_2026-12-28.json).

## E. Default parity and decision

Compared with exact Phase XVIII checkout: default inference 27/33 raw,
33/33 under explicit latency/process-pointer projection, exact raw
restored owner and actual wake ticks. Default native training initial,
whole cortex, SLL, RNG, clock, training metrics and native free receipt
match across three seeds; full raw posttraining hashes across separate
processes differ, while within-owner full rollback is exact in each.
[Parity receipts](cam_phase19_default_parity_2026-12-28.json).

Selected CPU contracts + CAM: **3,240 passed, 8 skipped, 15 subtests
passed**, 255 selected entries (250.38 s). Six new focused tests
including interleaved/missing/conflicting chronology, actual sleep
sequence writing, refusal of legacy/read-only scope, and actual
unattested singleton abstention. NightLab/native-generation seam
**1,007 passed** (77.24 s, not additive unique counts). Compilation/diff
check pass.

**Decision:** scoped chronological SWR is a successful native
sequence-learning experiment with equal episode dose; coverage/observed
need provides further benefits but not uniform superiority. Do not
activate by default or attribute a living-organism language/retention
gain without verifying real resident provenance, physical clocks,
cortical replay owner and separate retention. Next: joint exact-anchor
integration study of the newer native training, compression and
adaptive context controls and explicit resident chronology preflight.
