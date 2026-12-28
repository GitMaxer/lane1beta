# CA3 Fix #44: actual native train-read span expansion — fixed mechanistic negative
[Preregistered design](../../native-read-span-preregistration.md), [policy](../../read_span_policy.py), [driver](../../driver_read_span.py), [audit](../../read_span_analysis.py), [full per-identity summary](summary.json). Runtime a352312e/c91c016e, prior commit b7b577a1. Same previously A-qualified seed1883 short panel; this is a paired mechanism experiment, NOT fresh independent efficacy replication. Prior capped r^-2 B content/STOP/projected+freeze control versus adding eight fully qualified actual **free-read vectors from FOUR old A TRAIN prompts only**, content and learned EOS, to 69 teacher update reads. Each added read reproduces the actual native score SHA under Wpre. No heldout, B prompt or later observations enter protection. Increase actual basis rank **69→77**, not redundant directions. Same fixed SVD cutoff, r^-2 cap4 content only, redundant correct STOP W gate, E/T/Mesh/router write inhibition, same native upstream credit and B120/240/360. No inference-time changes.

## Same-owner actual result
One genuine A360 acquisition A8/8 including all four newly acquired lexical heldouts, B0. Both arms restore the exact same full A owner, repeat all16 native preB rows exact, and terminal owner restored. Baseline repeats **80/80 historical free raw rows** (32 initial/A + 48 B); all ten panel restores pass. 160 actual free rows/1479 physical eval ticks, 1080 train ticks/207 genuine scored updates (single shared A prefix; both B branches each360). Guard exits0 peak1095.6 MiB; CPU only.

| B ticks | teacher-only A/B | expanded A/B | old A available baseline/expanded | new B available baseline/expanded |
|---|---:|---:|---:|---:|
|120|6/0|6/0|8/8|8/8|
|240|5/1|3/0|8/7|8/4|
|360|4/4|4/4|8/8|8/8|

All counts /8 unless explicitly marked. At B240 the expanded arm has one old A and four B genuinely unavailable onsets; do not score these as observed wrong content or infer erased weights from silence. Of seven available A, three exact; of four available B, zero exact. Availability recovers at B360, and both arms end with exactly **same four correct A identities and four correct B pink identities**. A tan2/4, red2/4; B blue0/4, pink4/4, 2/4 B lexical heldouts (both pink) in both. Baseline every B onset pink at B360; candidate seven pink and one old tan, no correct blue. Thus no improved discrimination, no joint gate, no default activation.

## Why protecting more fixed reads was not enough
The intervention successfully preserves the expanded basis: full-vocab score L2 drift B360 teacher-only baseline 1.06e−5 on teacher span, but **3.312** on expanded span versus **1.13e−5** on the expanded arm (teacher span 1.06e−5). Exact E/T/Mesh/router stored hashes within all six B waves. PreB four old native train onset residual fractions under expanded basis essentially zero (approximately FP64 rounding), versus baseline .065–.104. At B360 those live native train reads have residual fractions .208–.452 even against expanded basis. A fixed subspace protects its own scores, not the future incoming read.

**Detached exact crossover:** 91/96 eventful pre/post paired onset rows fully reproduce both native full-vocab score hashes; five unavailable rows explicitly abstain (expanded B240). None of the qualified pairs has hash mismatch. No substitution for missing reads.

| B dose | baseline A rank1 Wpre/Rpost | baseline A Wpost/Rpre | baseline actual A | expanded A rank1 Wpre/Rpost | expanded A Wpost/Rpre | expanded actual A |
|---|---:|---:|---:|---:|---:|---:|
|120|5/8|8/8|6/8|5/8|8/8|6/8|
|240|4/8|8/8|5/8|4/7|7/7|3/7|
|360|6/8|8/8|4/8|5/8|8/8|4/8|

All A native actual first-token successes in table are also full content+EOS successes. In expanded B360, actual new W on *all eight* old onset vectors remains correct, yet new-W/new-read loses four. For lost tan-train1 and tan-heldout1, old W on actual new read still prefers the target, but combined observed W and changed-read values flip it to pink. For red-heldout0 old W on post-read is already wrong and new W further penalizes margin against pink. For red-train0 wrong tan, the observed W change partially improves the margin on post-read but is insufficient (not a blanket claim that all W changes harm A). These are detached observed-score decompositions, not switched native physical trajectories.

For expanded final post-read target-vs-actual strongest foil, the W margin change along protected parallel component is near zero; all large adverse terms occur off-span: tan-train1 ~−10.006, red-heldout0 ~−11.166, tan-heldout1 ~−12.455, versus parallel terms rounding near zero. In all three cases actual post margin still negative. These large differences are *change in target-vs-specific-foil score* not actual final margins. Same qualitative result in teacher-only arm. This directly supports the failure mechanism: native future read drifts into unprotected residual and interacts with B writes. Enlarging the static reference span by eight correctly sourced native vectors does not prevent it.

## Plasticity cost and cap diagnostics
On the same eight *baseline B360 free reads*, expanded span modestly lowers mean r=||residual||/||read|| .528→.515 and r<.5 2/8→3/8. These are frozen free reads, not teacher updates. On each arm's actual eventful B CONTINUE teacher writes:
| B wave | live r<.5 / count teacher-only vs expanded | mean r teacher-only / expanded | actual content W delta norm teacher-only / expanded |
|---|---|---:|---:|
|1|10/12 vs 11/12|.392/.382|7.842/7.712|
|2|0/12 vs 1/12|.581/.566|8.278/8.489|
|3|3/11 vs 4/11|.542/.531|7.427/7.509|

For the ideal same-input rank-one update the capped projected alignment is min(1,4r²); r<.5 cannot fully compensate. More cap hits in expanded arm, but total actual content W delta norms remain similar (23.547 vs23.710), so data do not support simple overall write starvation as explanation. Both 69 genuine B scored positions, with exactly 35 content each; different STOP correction costs (.489 vs .705), not matched total actual norm. Native content mean margin at final −.696 vs −.787; same-read detached post rank1 7/11 vs8/11, yet free blue discrimination absent. The protected span increase is real and technically successful but *no behavioral benefit* in this fixed cohort. The temporary availability drop is a live trajectory effect, not isolated causal physiology.

Next direction: prospective train-only stabilization of **read trajectory**, e.g. isolate source/read dynamic drift versus allocation, preserve independent W/read audit and actual A/B role discrimination; do not simply keep accumulating static directions or duplicate Codex margin/age controls. No production/main modification.

Reproduce with prior scripts and source checkout a352312e, same public assets, fresh log paths, CPU single-thread environment:
```sh
PYTHONPATH=<checkout> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python linux_guard_1800.py python -u launch_read_span.py seed1883-credit.jsonl experiment_order.py consistent_balanced seed1883-trace.jsonl driver_read_span.py --assets <ROOT> --seed 1883 --panel short --order balanced_colors > seed1883-native.jsonl 2> seed1883.guard
python read_span_analysis.py <results-dir> <extracted prior fresh seed1883 same-read-comp native jsonl>
```
All W matrices remain in disposable memory; raw score hashes, read vectors and derived cross scores plus actual native/credit/imprint receipts included. SHA256SUMS covers result files.
