# Ask to Test #22: independent W-only factorized native credit and W/read attribution
Request [8153868805](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8153868805), related #44/#40/#37. [Preregistered design](preregistration.md), [policy](factorized_policy.py), [driver](driver_factorized.py), [auditor](analyze.py), [summary and per-identity cross receipts](summary.json). Exact native runtime SHA c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a, base a352312e1feddc8a0db04be4af42655a156bafc4; executed on unchanged runtime of ca3-fix b7b577a1. Torch 2.14.1+cpu, 1 thread, public synthetic full GPT-2 BPE 50,257. Different Torch from request. The comment supplied conceptual terms but no retrievable author script/ZIP or exact coefficients, so this is a fixed **independent formalization**, not an assertion of author code parity: conditional non-EOS CE + unit-temperature logistic target/EOS pair for CONTINUE, logistic EOS vs strongest native content for STOP. Equal weights, no inference filters, no replay/fit, no projection/freeze. Norm sham scales native full-vocab CE error to the factor error norm on each arm's own bound score. Actual native original upstream CE, teacher receipt, physical learning paths unchanged at each write; future trajectories may diverge. Norm sham is locally norm-matched, not equal realized cumulative budget across different trajectories.

## Same acquired owner per seed
Both seeds (historical 1877 short and previously unused 1885 long/fragment fixed before its run) genuinely acquire A8/8 including all four new lexical heldouts and B0. A native consistent balanced A360 exactly once per seed, then three B arms using one same-local native transactional snapshot and restoring original full digest. All six repeated preB16 raw panels exactly match their own same-owner A boundary; all six terminal arm restores and 22 group restores pass. **352 actual free rows, 3139 physical eval ticks, 2160 native training ticks, 412 genuine scored updates**; first stage only counted once per seed, repeated free gates counted as real evaluations. Guards exit0, peak974.9/981.8 MiB. No GPU. No snapshot file or weights published, disposable synthetic in-memory only.

### Historical panel seed1877, B120
| Native policy | old A (/8) | old A heldout (/4) | new B (/8) | new B heldout (/4) | immediate EOS (/16) |
|---|---:|---:|---:|---:|---:|
|ordinary CE|2|0|0|0|14|
|norm sham|6|2|5|3|0|
|factorized CE+roles|8|4|0|0|0|

The request's **A2→6→8 retention pattern reproduced**, including A heldout 0→2→4. All three 20/24 genuine native scores, 10 CONTINUE+10 STOP, 4 eventless. Stock and factorized new B0 as reported; norm sham differs materially from author's B0: actual B5, both colors represented and 3/4 new heldouts, with wrong color on three B cases. The independently formalized norm sham scales content CE more strongly (mean factor norm ~2.184 on its actual CONTINUE receipts, mean CE norm~1.014). Actual total W delta stock6.315, sham9.483, factor9.350 (not budget-matched across paths). Factor content predicted rank1 zero and same-read post rank1 zero; sham post rank1 1/10. Factor eight B answers not learned B (seven old A tokens; one incorrect new B color). This exact difference in acquisition and immediate EOS from the request is reported, not tuned away. Request author code needed to establish formula parity.

### Fresh panel seed1885, fixed B120/240/360
| B ticks | stock A/B | norm sham A/B | factorized A/B | factorized heldout A/B (/4 each) |
|---|---:|---:|---:|---:|
|120|1/0|3/4|**8/1**|4/1|
|240|0/1|0/5|**2/6**|0/3|
|360|0/6|0/6|0/6|0/2|

All counts /8 unless indicated. At B120 factor native heldout-1-orange emits correct content10912 + EOS50256, actual respective margins +.049615/+1.958379; no preB new B successes. Thus a real new heldout response coexists with full A retention on a fresh qualified owner, though near margin and not full discrimination. At B240 both B colors acquired (6/8 total, 3/4 lexical heldout), but old A falls to2/8, all old heldout lost. At B360 every arm A0 and B6; no joint gate pass. All 16 actual free onsets available at every B dose. Factorized early protection does not persist with training saturation. Actual B genuine updates stock 24,23,24; sham24,24,24; factor23,24,23. Different eventful counts are measured trajectory effects, not fixed exact matched event population. Combined 273 genuine B writes validated with exact bound receipt, genuine role/prefix, original native CE vector and W writer. Factorized does not preserve old content by simply freezing it as it continues learning new terms.

## Exact qualified W/read crossed attribution (detached, first-token onset only)
For all **192 actual paired eventful first reads**, pre/pre and post/post full-vocabulary score SHA exactly reproduce both actual native observed scores. Cross rows compare fixed vectors with the other W; not a new physical inference/trajectory. Native full-sequence exact checked separately. Both endpoint matrices stayed in local memory, no checkpoint published.

| Seed / arm / B dose | A Wpre/Rpre | A Wpre/Rpost | A Wpost/Rpre | A Wpost/Rpost |
|---|---:|---:|---:|---:|
|1877 stock120|8|8|3|2|
|1877 norm120|8|8|8|6|
|1877 factor120|8|8|8|8|
|1885 stock120|8|8|2|1|
|1885 factor120|8|8|8|8|
|1885 factor240|8|8|7|2|
|1885 factor360|8|8|2|0|

All /8 rank1 first content. In 1877 stock, Wpost with old read alone loses 5 of 6 old onsets (including all four heldout), reproducing request's W interference attribution; Wpre on new read correctly predicts all eight. One additional loss requires the combined observed changes. In norm-sham, both isolated crosses preserve all eight, but actual post/post loses two tan heldouts to new tokens while B5 on actual post/post, zero on either isolated cross. With fresh factorized at B240 five of the six old losses require the combined observed W and changed-read values; Wpost/Rpre alone has only one loss and Wpre/Rpost none. By B360 W alone on old reads sufficient for six losses, all eight lost on actual post/post. Therefore both **direct W interference and an interaction with changed spiking read** are measured depending on dose and policy. This is stronger than equating score or feature hash differences with causality, but not a crossed physical trajectory.

Next test direction: protect appropriate first-stage content-vs-B margin on *future eventful read trajectories*, not only train-span scores; contrast prospective training-only credit or read stabilization with native trajectory and detached crossed audits, not more dose selection. No default activation.

## Reproduction
Use an authorized disposable checkout of base a352312e, same public assets under ROOT/data/gpt2, copy the probe scripts to a fresh directory, set PYTHONPATH to the checkout; set OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1. From probe directory:
```sh
python linux_guard_900.py python -u launch.py seed1877-credit.jsonl experiment_order.py consistent_balanced seed1877-trace.jsonl driver_factorized.py --assets ROOT --seed 1877 --panel short --order balanced_colors > seed1877-native.jsonl 2> seed1877.guard
python linux_guard_1800.py python -u launch.py seed1885-credit.jsonl experiment_order.py consistent_balanced seed1885-trace.jsonl driver_factorized.py --assets ROOT --seed 1885 --panel long_fragment --order balanced_colors > seed1885-native.jsonl 2> seed1885.guard
python analyze.py . 1877 1885
```
Public GPT-2 vocab/merges digests: 196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783 and 1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5, same previously tested public assets. Checksum manifest covers all report/code/raw blobs. No main modifications.
