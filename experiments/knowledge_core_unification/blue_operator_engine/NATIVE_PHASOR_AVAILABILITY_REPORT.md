# BLUE — Prospective physical phase availability and amplitude ladder

## Fixed protocol

Previous post-entry experiment on two independent native owners showed >6× increased actual cortical AB/BA contrast yet no specific phase decoding; all four-tick windows still had a single near-saturated eventful tick (#2). Hypothesis: changes in the amplitude of the actual cortical relay might reduce that saturation and enable more distinct eventful phase bins, or might simply suppress spiking. This is diagnostic, not a proposed permanent intervention or physiology reset.

Fresh owners 13611/13617, disjoint actual BPE ID inventories across FIT18/CAL8/HELD18, three unique BPE IDs each, and mutually disjoint from previous phase source banks. C phase rank projection and fixed noncommuting AB/BA as earlier: lossy amplitude and continuous phase, balanced 3+3+2 events/tick, all 32 channels once per cycle. No semantic target/teacher, no native learning. Actual cortical guarded instance wrapper only (preserves read-only callable), immutable mathematical frame.

Amplitude factors 0.25, 0.5, 0.75, 1, 1.25 relative to **current actual measured relay norm**, applied after entry integration. Six 4-tick arms per factor: AB/BA, shuffled_AB/BA (same sparse balanced support), static pooled (same angle/norm, greater support density), and amplitude-only base (angle0 reference). Phase/sham/static use exactly 0.22rad tangent angle to actual relay and norm factor×relay norm; authoritative ZoneEventFrame.router_input must match requested vector bitwise. Relays can evolve differently in closed-loop arms, so matching is to each actual local base, not absolute equal energy across factors or even guaranteed equal cumulative internal norms. No physiology reset or learned weight changes. Every actual physical/chemistry and cortical clock advances exactly one per input. Exact dynamic/RNG reset per window, periodic full SHA and W checks, strict outside rollback; all latencies/chemistry retained. Reference factor1 AB fixed exact replays on first FIT+HELD sources.

### Factor selection before HELD

For each source and factor, define:
- eventful bin: at least one actual zone spike;
- usable bin: actual zone spikes between 5% and 80% of the full 256-neuron zone population (inclusive);
- saturated bin: >80% actual zone spikes.
- paired robustness: minimum usable/eventful count across all six true/sham/static/base arms for the same source.

Only FIT and CAL physical availability and normalized actual router AB/BA L2 contrast are read by gate. HELD cannot even have been presented at lock. Rank factors by: qualified (median usable bins≥2 on both FIT and CAL), min paired median usable, min paired mean usable, min paired mean eventful, min median normalized AB/BA contrast, then smaller factor. A best diagnostic factor without ≥2 bins is explicitly **not qualified**. The complete ladder is evaluated on HELD after this lock, no switching based on HELD decode.

Decode prespecified external ridge: actual spikes and continuous combined/Mesh, FIT observed phase labels, CAL regularization, HELD only evaluation; compare matched, opposite-label, sham-as-true, static/base-as-true, separately trained sham-own label. Actual phase labels describe the supplied signal, not acquired knowledge. Chance about 1/4 of active channels; fit-only prior included. Distinction of actual physical trajectories is not itself proof of decodability.

### Conditional separate multi-window opportunity diagnostic

If locked factor still has median paired eventful bins≤1 on both FIT/CAL, but one modal tick is eventful in ≥50% of true/sham FIT+CAL windows, run predeclared diagnostic. Fix modal tick from those observed availability counts only. First 8 FIT/4 CAL/8 HELD sources in each split, six arms (rotate_AB/BA, repeat_AB/BA, rotate_sham_AB/BA), four independent exact-reset windows (16 physical ticks per arm/source). Rotated schedule puts each original bin in modal tick once; repeat control keeps same bin four times, equal physical windows/ticks and amplitude/angle. For offline full-cycle reconstruction align each independent window's modal-tick observation to intended original bin; repeated control asked to reconstruct all bins from same repeated slot. Shuffled-own labels also tested. Earlier/later pulses are also rotated, so not isolated bin-only intervention. This is **independent multi-window opportunity**, not single-window temporal integration, acquisition or a free 16→4 tick optimization. No trigger decision from HELD.

No automatic permanent amplitude adjustment, no native semantic claim. Any factor failing availability or matched specificity must remain negative.

## First prospective owner 13611

5 280 primary +1 920 independent-window diagnostic +4 preflight +8 exact fixed replay =7 212 committed ticks. 1 805 dynamic/RNG and80 full SHA restores, 1 803 named dynamic W and78 sampled full W audits; exact full outside rollback. 6/6 unit contract tests. All five factors on FIT/CAL have zero paired usable bins, exactly one eventful bin (tick2), median AB active fraction 92.2–93.8% even at 0.25×. No factor qualified. Diagnostic lock 0.5× because normalized contrast ranking differs only at ~1e-9; **not a substantive optimum**. HELD reproduces one saturated eventful bin in all factors and controls, paired usable bins0. No gain in temporal opportunity from lowering amplitude in this tested range.

Selected diagnostic 0.5×: HELD spike tick272/1152 against fit-only prior288, opposite265/sham268/static259/base260, shuffled-own280; Mesh tick261 versus prior288 and controls260–266. No matched specific gain. Some other factors beat one comparator but not the preregistered full control family; those are not selected post hoc.

Opportunity diagnostic fixed modal tick2. All480/480 independent reset windows eventful there; 120/120 repeated-window physical receipt comparisons exact. True rotation exposes all phases but binary output all four identical in23/40 source×AB/BA cases; only1/40 all four distinct. Router and Mesh vectors all four distinct in40/40 true and40/40 shuffled rotated cases; repeated vectors identical. 512 held active event labels: spike rotate133, repeat128/opposite127/sham-as-true127, shuffled-own135. Mesh rotate125, repeat128/opposite128/sham130, shuffled-own134. No specific reconstruction; multi-window extra exposure is not a solution to single-window physiological phase coding.

## Independent repeat and joint outcome

**14 424 verified physical ticks**: 10 560 primary ladder, 3 840 independent-window opportunity, 8 preflight, 16 fixed replay. 3 610 exact dynamic/RNG and160 periodic full state SHA restores, 3 606 named dynamic W audits, 156 sampled named full W audits; both exact outside full rollback. 264 mutually disjoint native BPE identities, previous phase source banks excluded. Same exact HMT14/Flat runtime. ~228s and254s owner elapsed including all physical operations, guard checks and checkpoints. No GPU. All windows were physical, no semantic token or native learning.

### Actual availability, locked before any HELD

On both owners FIT/CAL and HELD all five factors had paired median usable=0, mean=0 and paired eventful bins=1. In every phase/sham/static/base arm and every factor the only eventful physical tick was #2. The actual median held AB burst size as fraction of full 256-neuron zone population:

| Actual local norm factor | 13611 | 13617 | Usable bins (both) |
|---|---:|---:|---:|
| .25× |.9219|.8965|0|
| .5× |.9297|.9063|0|
| .75× |.9316|.9141|0|
| 1× |.9336|.9180|0|
| 1.25× |.9355|.9219|0|

Neither lower saturation enough to create a usable bin nor added temporal bins in this dose range. It also did not simply silence the native cells: one large burst persisted. Diagnostic locked factors .5 (13611) and .75 (13617) are **unqualified**, selected by normalized actual contrast tie (<4e-7 across factors), not meaningful optimum. Max actual norm ratio error6.86e-9, angular error1.68e-8 rad across phase/sham/static. Measured amplitude differences are actual physical interventions; do not treat different factors as equal energy. Mesh trajectory distinctions are 88/88 true and sham pairs across every factor; binary pair distinction variable, not sufficient for decoded phase.

### HELD readout

Lock-selected factors on each owner, 1 152 active event labels per owner. Tick-specific primary: spike matched272/273 (owner13611/13617), fit prior288/288, opposite265/279, sham-as-true268/277, static259/268, amplitude-only base260/280, sham-own280/310. Mesh tick matched261/280, prior288/288, opposite263/287, sham260/277, static261/265, base266/287, sham-own284/292. No independent specific gain. All factor curves retained; none was promoted using HELD.

| Actual norm factor | Spike tick true matched /2304 | Mesh tick true matched /2304 |
|---|---:|---:|
| .25 |561|556|
| .5 |554|539|
| .75 |531|542|
| 1 |551|531|
| 1.25 |543|553|

These numbers are not a factor-selection criterion; each factor has its own FIT/CAL readout on disjoint source data. Chance576/2304, all matched tick results at or below chance. Some trajectory/pool values differ modestly from controls; they fail a stable cross-owner specific improvement and do not qualify phase interpretation.

### Equal-budget independent-reset opportunity

Both owners triggered the predeclared criterion at modal tick2 using FIT/CAL only. Each of six arms per source got exactly four independent4-tick windows, total16 physical ticks, with exact reset before every window. Both owners: all960/960 independent windows eventful at modal tick2, 240/240 repeated-window physical receipt comparisons bitwise exact. Across 80 true rotated source×AB/BA cases, 33/80 have all four emitted binary patterns identical despite four intended slots, only6/80 all four distinct; shuffled31/80 identical and3/80 all4 distinct. Actual modal router and Mesh four distinct vectors80/80 true and80/80 shuffled, while repeats all identical. Distinct physical phase directions reached the router; raw continuous differences do not guarantee interpretable phase.

| HELD 1 024 active labels (8 sources/owner ×2 AB/BA ×4 bins×8) | Rotated true | Repeat same bin | Opposite label | Sham as true | Sham own fit | FIT prior |
|---|---:|---:|---:|---:|---:|---:|
| Native zone spikes |253|256|251|254|266|256|
| Native Mesh/combined |260|256|248|256|262|256|

Owner1 spike rotate133 vs128 repeat; owner2 rotate120 vs128. Mesh rotate125 vs128 and135 vs128, respectively; no independently replicated specific gain. The separate repeated-input model also remains near intercept. Equal total real physical ticks and exposure do not mean this 16-tick procedure establishes single-window acquisition; it only tested whether each input bin can be decoded if presented at the same available physical tick in separate reset windows. **It cannot establish that here.**

### Reproduction

From workspace outside checkout, exact overlay on PYTHONPATH:

```bash
PYTHONPATH=/path/to/hmt14-overlay:/path/to/deps:/path/to/checkout \
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python -m experiments.knowledge_core_unification.blue_operator_engine.test_native_phasor_availability
PYTHONPATH=/path/to/hmt14-overlay:/path/to/deps:/path/to/checkout \
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python -m experiments.knowledge_core_unification.blue_operator_engine.native_phasor_availability \
 --assets /path/to/blue17_assets --out native_phasor_availability_evidence.xz
```

6/6 unit contract tests. Lossless actual primary and opportunity arrays, source/pulse/router norm/angle, tick and replay receipts in native_phasor_availability_evidence.xz; aggregate and extra repeat parity in native_phasor_availability_evidence_summary.json. **Decision: no amplitude factor qualifies; no automatic amplitude policy.** Further noninterventional comparator instrumentation is separately recorded in the burst localizer, not part of this ladder's 14 424 physical tick count.
