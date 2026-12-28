# Independent audit — TDR physical cue phase × source-bound CA3 read routing

**Status: verified historical mechanisms; no new native run, no release gate.**
This is a read-only distillation of [phase factorial #44, exact commit `0a3f05b8`](https://github.com/GitMaxer/lane1beta/tree/0a3f05b8998a816a276321a3224cec2fca090082/tools/probes/ca3_fix/results/tdr-phase-factorial)
and [earlier proposal/route controls, exact commit `b0e7f9a`](https://github.com/GitMaxer/lane1beta/tree/b0e7f9a7a9b5b780bf866d9a47b4d3bb8727283c/tools/probes/ca3_fix/results/tdr-proposal-route).
Historical native runtime pin `a352312e1feddc8a0db04be4af42655a156bafc4`,
source SHA `c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a`;
actual CPU 4×256 native Mesh output 50,257 tokens. We do not rerun or alter
active CA3-fix A-only discrimination, Frontier 02.4/Causal Stability,
`frontier_tdr_ablation`, or any teacher/inference policy. No current-main
execution, user checkpoint/computer, GPU or paid compute.

## Independent verification

`audit.py` is a standalone stdlib ledger reader, not the original audit or
native runtime. It reads immutable raw JSONL.GZ in exact public Git pin,
rejects bad checksum, incomplete panel, duplicate case, bad read hash,
missing/changed event/decision, partial vocabulary, broken physical frame
ticks, inconsistent exact content + EOS, or unmatched restore/arm owner.
Training credits and actual `spiking_token_updates` must match, clocks and
phase-pair owner receipts are checked. Actual source receipts are matched by
arm/label/case and proposal-receipt → actual-proposal pairs by identity,
phase, position, actual candidate count, actual source norm/count and full
vocabulary; route anchor → actual source → native receipt triples by
sequence and per-case position. No missing data is reconstructed.

94 exact pinned Git blobs (38,316,265 compressed/source bytes), each size,
Git blob SHA-1 and SHA-256 verified; all **59/59** published `SHA256SUMS`
entries match. Exact per-run summary vs combined summary and reported
native family/color/heldout/onset counts match. Independently rehashed
supplied 516-dimensional float32 read vectors using the historical typed
`data_sha256` framing in `a352312e/ziwago/organism/trainer_handoff.py`.
Rehashed supplied 64-dimensional source/mixture/transmitted vectors, not
an assumed reconstruction of scores or physical events. Raw native full
scores are not exported; their recorded SHA and full-vocabulary receipt
are checked for consistency, **not recomputed from absent full logits or
weights**. Runtime owner digests are recorded/compared; the private whole
native snapshot is not available for recomputing from hashes alone.

| Exact independently recomputed totals | Phase factorial / anchor / fresh (4 processes) | Earlier proposal / gain / bank / fresh (6 processes) |
|---|---:|---:|
| Complete group-restored free calls | 688 | 1,072 |
| Complete restored 16-case panels | 43 | 67 |
| Partial free rows | 0 | 0 |
| Actual physical eval ticks | 6,363 | 9,927 |
| Actual train ticks | 3,240 | 6,840 |
| Actual credited updates | 623 | 1,312 |
| Exact typed raw read vector SHA | 1,417 / 1,417 | 2,201 / 2,201 |
| Exact cue/source vector SHA | 5,504 / 5,504 | 8,576 / 8,576 |

All 10 processes had guard exit 0. Across them **3,618/3,618** stored native
read vectors and **14,080/14,080** source/context vector digests independently
reproduce bit-exactly. These are counts of recorded tensors, not independent
trials, not an efficacy estimate. Prior and new known seed runs are repeated
controls. Raw rows checked by complete decoded JSON object identity, not by
approximate aggregate score agreement.

Historical exact parity of complete overlapping arm+label+case rows with
prior `b0e7f9a` data: 160/160 per known seed1883/1885 (10 panels ×16),
112/112 anchor (7 panels ×16). The phase README says 144 per known seed,
whereas its own `historical_raw_parity` summary lists all 10 panels incl
both `preB_repeat` repetitions, and exact raw intersection yields 160.
Excluding one redundant preB 16-case repeat gives 144; the README does not
specify that exclusion. Both preB panels are exact same-owner repeated
controls, not fresh efficacy. Report the scope explicitly rather than
silently treating 288 as the full overlap or inflating independent samples.
No cross-run full-owner byte parity assertion.

## Phase factorial: actual complete free content + learned EOS

`on/off` means *physical TDR source cue* on/off in learning/expression,
not TDR search disabled. 1,038/1,038 paired actual proposal receipts
verified: 530 seed1883, 508 seed1885; all actual five readout candidate
columns and all 50,257 Mesh outputs, **520 omissions exactly zero source
norm and count** (267 +253), 288 actual training distributions and 750 actual
free distributions with per-case identity and exact group rollback. No
output mask. Two known A8/8 starting owners; genuine independent B arms,
same owner within expression crossover and exact A restore between arms.

| Known panel / B dose | Train on / read on | Train on / read off | Train off / read on | Train off / read off |
|---|---:|---:|---:|---:|
| 1883 short B120 | A6 / B0 | A6 / B0 | A6 / B0 | A6 / B0 |
| 1883 short B240 | A5 / B1 | A4 / B2 | A6 / B0 | A5 / B2 |
| 1883 short B360 | A4 / B4 | A5 / B3 | A5 / B5 | A5 / B8 |
| 1885 long B120 | A8 / B0 | A7 / B0 | A8 / B0 | A7 / B0 |
| 1885 long B240 | A8 / B2 | A7 / B2 | A8 / B2 | A7 / B3 |
| 1885 long B360 | A6 / B6 | A6 / B3 | A6 / B6 | A6 / B4 |

Each A/B out of 8. Every one of 384 individual factorial free cases had an
available first event and all decisions eventful (not only final doses).
Final individual colors and heldout denominators, order as table:

| Seed | A colors (each /4) | A heldout /4 | B colors (each /4) | B heldout /4 |
|---|---|---|---|---|
|1883 | red 2,2,2,2; tan 2,3,3,3 | 2,2,2,2 | blue 0,2,3,4; pink 4,1,2,4 | 2,2,3,4 |
|1885 | black 3,3,3,3; white 3,3,3,3 | 2,2,2,2 | orange 3,2,3,3; purple 3,1,3,1 | 3,1,2,1 |

The raw per-case paired effects reveal cancellations that aggregate totals
hide. Define binary exact H for the matched cue under each condition;
read-off effect within train-on = H(on,off)−H(on,on), within train-off =
H(off,off)−H(off,on); difference-in-differences = latter minus former.
This is descriptive paired interaction on the same recorded cue panel,
not p-value or independently sampled effect estimate.

- **1883 B360 read-off after train-on:** two blue gains
  (`B-train-0-blue`, `B-heldout-0-blue`) and three pink losses
  (`B-train-0-pink`, `B-train-1-pink`, `B-heldout-1-pink`), net −1/8;
  read-off after train-off gains three (`B-train-0-pink`,
  `B-train-1-blue`, `B-heldout-0-pink`), loses none, net +3/8.
  Aggregate interaction +4/8, but individual interactions are +1 (four
  cases), −1 (two), +2 (one), 0 (one), not a universal read switch.
  Training-off with read-on gains three blue but loses two pink. Earlier
  A and B240 effects differ; all per-case effects and actual output IDs
  stored in ledger. A5 recovers one old **train** tan, old heldout remains
  2/4, so B8 is not joint continual learning.
- **1885 B360:** expression omission loses three B after on-training and two
  after off-training; no B gains in either read-only switch. Read-on
  macro B6 unchanged if changing training cue, but swaps `B-train-1-purple`
  gain for `B-heldout-0-purple` loss; B heldout3/4→2/4. Equal aggregate
  accuracy is not equal knowledge or retention. At B120/B240 omission
  consistently loses `A-heldout-1-white` regardless of training phase.

## Source-bound CA3 route evidence (bank-separated long1885 B360)

Four read-only panels on the exact same authentic B360 owner:
stock A6/B6; selected native CA3 unique registered domain anchor A7/B6;
conditional physical TDR suppression A6/B6; anchor + suppression A6/B6.
No learning between panels. All 64 first events available and complete
responses eventful. Three alternate runs each32/32 actual anchor-domain
receipts, exactly six route disagreements (three A cases × two positions:
`A-train-0-black`, `A-heldout-1-black`, `A-heldout-1-white`). In all three
alternates, **13/16 non-conflict complete raw free rows exactly identical
to stock**, and precisely three first-read SHA and first-score SHA changed.
Anchor-only changes actual bank score in 6/32 calls, leaves TDR source
unchanged; suppression alone changes TDR physical source in 6/32 calls,
leaves bank scores unchanged; joint changes both in those six only.
All five proposal columns and 50,257 Mesh output preserved.

| Conflicting A cue | Stock margin | Anchor | Suppress | Joint | Exact outcomes (same order) |
|---|---:|---:|---:|---:|---|
|Train 0 black | .912827 | .567527 | 1.042905 | .743107 | 1,1,1,1 |
|Heldout 1 black | −2.518748 | −1.173299 | −2.623115 | −.489356 | 0,0,0,0 |
|Heldout 1 white | −2.348269 | **+.286545** | −4.916488 | −.595472 | 0,1,0,0 |

On heldout white, bank anchoring helps exact native content + EOS only
when physical TDR remains present: interaction −1 on that case, not a
safe conditional joint rule. The observed wrong old black still wrong
(rank2 even after joint). Anchor exact old heldout white restores A heldout
2→3/4, white4/4 but black3/4; B remains6/8 both new colors3/4 and B heldout
2/4. Disagreement is actual source provenance, not a correctness signal.
Actual score change does not guarantee decision correction. Per-call hashes,
pole/domain binding, stock/anchor routes, actual source change and paired
case margin/rank results are included. No post-hoc gate based on target or
known heldout identity.

## Earlier controls corroborate, but do not establish deployment

- Prior cue-only-off vs true-TDR-off: 48/48 complete matched raw free
  rows per seed1883/1885, six B train credit/score reports and actual W,
  bank and clock equal; whole-owner digests distinct. Cue-only actual
  physical zero with unchanged five columns in 168/168 and 163/163
  distributions, respectively. True-off zero recorded for same numbers.
- Proposal pruning separate: actual four of five admitted columns under
  budget3 on known 1883, final stock-pruned A5/B2 (available A7/8,B6/8),
  cue-off-pruned A4/B6 (available A8/8,B7/8, B heldout4/4). Unpruned
  cue-off A5/B8 all events. Thus an unchanged full-admitted context
  cannot justify eliminating retrieval selection at scale.
- Prior continuous input gain: syntax-cue gain A4/B8 versus readout-cue
  gain A4/B2. Reported final mean gains `.0333/.7696` are **last training
  wave + final free distribution** means (24+32=56 and 24+35=59 calls);
  final free-only mean `.04488/.75300`. Both actual transmitted hashes
  matched physically presented input receipts. Neither restores joint A/B.
- Prior top2 soft and uniform mixtures on same bank-separated owner each
  32 actual calls, 16 eligible, 14 changed bank score tensors; same A6/B6
  exact case identities and heldout2/4 each. No bank-mixture recovery.
- Prior exact anchor result reproduces all 112 raw rows in current anchor
  control; not fresh efficacy. Fresh1897 A7/8 (tan4,red3/4,heldout3/4),
  fresh1901 A4/8 (tan4,red0,heldout2/4), all 8 first decisions available.
  In 1901 all eight actual A outputs were `tan`+EOS including every red
  prompt; 1897 one red heldout `tan`+EOS. Both strict prior A8 acquisition
  gates correctly abstained from B (no reseed). A fresh cohort failing
  class discrimination cannot be counted as retention success.

## Prospective nonduplication / stop gate

**Do not turn either global TDR cue omission, route disagreement suppression,
anchor-only correction from a known panel, or learned-readout agreement
into default behavior.** Phase-specific learning and expression effects
are context- and case-dependent; acquired A and B coexistence is not shown.
CA3-fix already handles fresh A-only discrimination; do not duplicate that
teacher strategy here. Independent next validation only *after* strict
fresh A8 including both colors4/4 and old heldout4/4 with real eventful
content+EOS, using prespecified unseen seed/family pairs, no adaptive reseed.
If the gate fails, abstain from B. If it passes, compare native same-owner
route-only vs stock read with genuine B, keep per-case class/heldout exact
content+EOS, onset/event availability and true source provenance. Require
no old acquired identity lost and both A/B full joint gate before release
recommendation, across heldout seeds. No target information or learned
answer identity at read time. The historical finite panels do not justify a
general improvement claim, large-vocabulary retrieval pruning, or device port.

## Reproduction (no native runtime required)

Default unit/ledger checks use only checked-in derived data; no network,
Torch, models, GPU, native training or data assets:

```bash
D=reports/research/native_validation_roadmap/tdr_route_audit
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s "$D" -p test_audit.py -v
```

**13/13 passed** (0.018 s), including deliberate malformed synthetic
receipts for rejection only, plus exact pinned derived-ledger controls.
To reproduce the entire historical audit from source evidence, optionally
fetch the listed public immutable blobs (38.3 MB) into a fresh user-selected
scratch directory. No source raw archives copied into this branch; manifest
records every immutable path/commit/hash and the verifier checks all on read.

```bash
python "$D/audit.py" --inputs /tmp/tdr-pinned-inputs --fetch-public \
 --output /tmp/tdr-replayed-ledger.json
sha256sum /tmp/tdr-replayed-ledger.json
```

Expected exact raw replay SHA-256:
`a352f725b3ba34d36dc53373fa2e39e0add3ac50a606166289604748f2e41ec6`.
`ledger.json.gz` deterministic gzip SHA-256
`e5aa6a9c12fdb213ba809cf611ff1e524a15d6988e38807411a1116c0bb60880`.
`summary.json` records exact manifest and ledger hashes. Local full raw
replay was actually performed and verified; it is optional for routine
runner checks and required if independently revalidating raw inputs.
