# CA3 Fix #44: prospective fresh-seed replication of bounded content residual credit
[Preregistered design](../../fresh-residual-preregistration.md), [fresh driver](../../driver_fresh.py), [audit](../../fresh_analysis.py). Same runtime a352312e, same cap4 r^-2 B content-only hook [credit_gain.py](../../credit_gain.py) and strict A360 gate on prior short synthetic panel. New, prospectively fixed seeds 1881 and 1883; paired control vs same-read gain, no selection on heldout. Only driver changes admissible seeds/cohort metadata; no training or inference policy changes from earlier probe.

All four guards exit0 (689–792 MiB); **224 native free rows, 1874 physical evaluation ticks, 2160 native training ticks, 419 actual scored updates**. All 14 free-panel owner restore checks passed. Each fresh seed pair matched all 32 initial/preB native row payloads and all three A training schedules/raw scores/credits/physical receipts; W, CA3 bank, clock, poles, episode count, phase and Ado fields exactly match. Full cross-process aggregate owner digest differs after first train wave in both seed pairs, so do not equate observed native equality with full owner digest equality; each own free-panel restoration is exact. No GPU, no main modifications.

## Strict A qualification
- seed1881 both arms: A7/8, all four new lexical heldout acquired; one old train red actual eventful response tan+EOS. No B phase, by predefined gate. Not a negative B test.
- seed1883 both arms: A8/8, 4/4 newly acquired lexical heldout, B0/8. One of two fresh owners qualified for paired B trial; all attempted seeds reported.

## Fixed B dose, seed1883
| B ticks | control A/B | compensated A/B | control availability A/B | compensated availability A/B | compensated B heldout |
|---|---:|---:|---:|---:|---:|
|120|6/0|6/0|8/8|8/8|0/4|
|240|4/0|5/1|7/4|8/8|1/4|
|360|6/0|4/4|8/8|8/8|2/4|

Each A or B cell is /8. On this fresh A-qualified native owner, B4/8 emerges again while control remains B0/8, meeting the predefined *partial acquisition* replication criterion. **Important limitation:** at B360 all eight B first tokens are pink; only the four pink targets are exact, including both lexical heldout, and no blue case is correct. This is native acquisition of a new content token with EOS, not solved semantic discrimination. One blue case repeats pink before EOS. A compensated final A4/8: all four wrong are eventful, three pink intrusions and one old red→tan. A control A6/8 with two red→tan errors. Availability does not explain final difference; intermediate B240 compensated 16/16 available versus 11/16 control, a trajectory difference not isolated physiological causation.

Compared to exploratory seed1877 (B4/8, 3/4 B heldout, A5/8; both colors represented), the **new-token acquisition** result repeats, but content selectivity varies by seed. No joint retention/new skill gate pass. No broad claim of generalization or default activation.

## Actual credit audit, seed1883
| B wave | native target margin control / compensation | same-read post rank1 control / compensation | actual scored control / compensation |
|---|---:|---:|---:|
|1|−9.791 / −8.523|0/12 / 0/12|23/23|
|2|−6.581 / −2.080|0/12 / 1/12|24/24|
|3|−5.783 / −0.696|0/11 / 7/11|21/22|

All 137 genuine B credit receipts validated against bound eventful native prior and actual projected W receipt, gain factors match exact predeclared rule to 1e-6; all frozen-read pre-W scores exact; same-read post is detached from actual native post-W, not a physical free answer. Final wave compensated blue/pink native margins −0.924/−0.506, genuine scored blue5/pink6, mean gain3.366/3.424, post rank1 3/5 and 4/6, W delta sum3.469/3.957. Both teacher labels receive credit, but autonomous responses collapse to pink. Final protected train-span full-vocab L2 drift 1.02e−5/1.06e−5; E/T/Mesh/router actual hashes identical within each B wave. This falsifies interpretation that protected training-span scores alone prevent live read-space interference. Need prospective residual read-geometry analysis, contrastive credit or memory-specific routing, with same fixed native A/B joint gate; do not treat heldout accuracy alone as class discrimination.

[Full summary including target-wise native credit and first-token histograms](fresh-summary.json); raw gzip traces, native, projector, credit receipts and guard logs included per arm; SHA256SUMS covers results.
