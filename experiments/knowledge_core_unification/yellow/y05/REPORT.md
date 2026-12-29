# Y05 — native causal STOP projector protection: acquired answers, limited retention

**RESEARCH ONLY / no promotion.** The factorized context preserves stable
memory anchor and actual phrase invariance; Y04 showed the remaining
native EOS competition. Y05 changes only the local native rank-one
projector read used in a real supervised STOP update. Earlier actual
scored ONSET reads are a bounded causal bank (no held/future rows); use
`x_perp = x − Q Q^T x` at the original native SGD W update with unchanged
CE error and gain. This is not an output mask, forced EOS, external W fit
or an inference change. See fixed `DESIGN.md` and source pins.

## Controlled actual native comparison

All six planned arms completed (stock observation, STOP projection,
rank/mass-matched random sham; seeds2971/2999), original Y04 acquisition
schedule and full 50,257 GPT2 vocabulary. Both stock observation repeats
matched the original Y04 factorized baseline, free metrics and expression
audit **exactly**. All 6 owners: 3,040 physical training ticks (6×480 A +160
B for only qualifying seed2999 guard), 584 scored native projector updates,
1,262 physical free-evaluation ticks, 280 complete native score vectors.
Every scored teacher position joins actual native W-before/teacher/clock
and real rounded native applied update. The independent audit reconstructs
the entire causal ONSET bank, SVD/rank/direction and theoretical actual
rank-one margin change from measured CE scalars; it matches the actual
before/after represented W margins. No fabricated prior row or test fit.

### Cause and effect at the actual STOP writer

A-phase alone (not mixing B into a matched comparison):

| Seed / mode | Prior ONSET margin instances harmed / observed | Mean actual margin drift | Mean native read norm ratio |
|---|---:|---:|---:|
| 2971 stock | 324/324 | −.3038293 | 1.0000 |
| 2971 sham | 324/324 | −.2478385 | .5939 |
| 2971 guard | **0/332** | +2.07e−9 | .6087 |
| 2999 stock | 332/332 | −.2828449 | 1.0000 |
| 2999 sham | 332/332 | −.2411006 | .6199 |
| 2999 guard | **0/340** | +1.80e−9 | .6598 |

Harm means a measured decrease >1e−6; these are repeated prior-feature
margin instances, not distinct memories. Actual A projected write max
absolute prior margin drift ≤8.96e−8; B max 9.10e−8 over another 150
protected instances. Independent sham computes the same current-owner
orthogonal budget, rank matched but random direction; evolving owners
realize slightly differing read-norm ratios, not numerically identical
cross-owner total write budgets. This is strong causal direction evidence
beyond simply reducing the STOP update magnitude. It does not guard later
representation drift or competing ONSET updates.

### Real native free generation (name and self-selected EOS)

| Arm | Seed2971 held /8 | Seed2999 held /8 | Newly acquired complete context pairs /8 |
|---|---:|---:|---:|
| Stock | 0 | 0 | 0 |
| Mass sham | 0 | 0 | 0 |
| STOP guard | **4** | **5** | **1** |

All pre-A held answers wrong. Successful held responses were originally
eventful wrong and now exact native name plus learned EOS (not only a
correct first token). Train counts 4 and 5, respectively. The guard keeps
8/8 exact train/held wrapper read and four different-partner read pairs
per seed. Actual EOS no longer wins at first position on any of the 16
guard held queries, and mean target-EOS margin improves from −1.8781 to
+6.2967 and −1.9205 to +6.3545. Native target-versus-other-content margin
remains near zero: many contexts still choose one shared content winner.
This is genuine narrow learning evidence, not comprehensive language.

### Actual B retention: negative

Only seed2999 guard achieved the preregistered A complete context pair;
only it entered B. Four new partner cases × two repeats × two waves =16
actual lessons/160 ticks at unchanged four CA3 anchors. Five originally
acquired held answers: **2/5 retained**, originally acquired full pair
**0/1 retained**, all old held exact 4/8 after B, new acquired held **0/4**.
No continual-learning success claim. STOP margins were still guarded
locally during B, so the remaining interference is not fixed by STOP
projection alone: new/competing ONSET updates and physical drift can
still destroy old context distinctions. Y06 separately tests targeted
same-anchor opposing-content ONSET protection atop the Y05 STOP rule,
with rank/mass sham, unchanged physical task and native EOS.

## Reproduction and limits

Actual source, Python3.12.16/Torch2.16 CPU/NumPy2.6.0, single thread.
Use inherited pinned native repo/assets and paths including `yellow/y03`
for the factorized context. `probe.py --seed 2971|2999 --guard
stock|stop_guard|mass_sham --repo ... --assets ... --out ...` requires
exact Y04 and guard hashes. Full compressed native evidence and independent
audit receipts retained. To run numerical plus adversarial audit tests,
use the **suite directory first** in PYTHONPATH (many detached lanes have
an `audit.py`; a broad Python path once imported another lane and was
corrected without changing any source/evidence). From `yellow/y05`:
`python -m unittest discover -s . -p 'test_*.py' -v`. All 11 new focused
tests passed: six projection cases, five actual archived native audit
controls. Earlier 80 tests passed in preceding phases. No G3/CUDA/6GB,
main or shared branch activation, whole-organism historical retention
claim or generic runtime hook admitted.
