# V464 Actual native certified shard upper-bound top-k

Actual 512 native resident source records, independently encoded physical query clocks 648, 36 mutation clocks across 4 windows. Strict partial shard upper bound, ties admitted, exact canonical final scalar scores for admitted candidate set against full comparator. Exact top1/top5, but CPU speed worse. Not approximate index substitution.

|k|Prefix|Queries|Prune|Complete ms|Certified ms|
|---:|---:|---:|---:|---:|---:|
|1|1|384|3.90%|91.56|1842.63|
|1|2|384|34.55%|91.56|1383.64|
|1|3|384|41.35%|91.56|1061.25|
|5|1|384|0.00%|83.39|1763.05|
|5|2|384|0.00%|83.39|1993.32|
|5|3|384|4.58%|83.39|2033.39|

Machine-readable [summary](summary.json). Research-only, no execution permission or default/native main change.
