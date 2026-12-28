# V463 Actual native certified shard upper-bound top-k

Actual 512 native resident source records, independently encoded physical query clocks 446, 36 mutation clocks across 4 windows. Strict partial shard upper bound, ties admitted, exact canonical final scalar scores for admitted candidate set against full comparator. Exact top1/top5, but CPU speed worse. Not approximate index substitution.

|k|Prefix|Queries|Prune|Complete ms|Certified ms|
|---:|---:|---:|---:|---:|---:|
|1|1|384|4.94%|68.08|1853.94|
|1|2|384|34.56%|68.08|1486.93|
|1|3|384|40.31%|68.08|1355.51|
|5|1|384|0.00%|96.44|2242.92|
|5|2|384|0.00%|96.44|1947.48|
|5|3|384|7.90%|96.44|1629.97|

Machine-readable [summary](summary.json). Research-only, no execution permission or default/native main change.
