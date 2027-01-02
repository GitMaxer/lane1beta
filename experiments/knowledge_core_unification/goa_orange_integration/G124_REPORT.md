# G124 — actual observed WISDM simplex calibrated set reading
Same G113 physical descriptor task and fixed G100 actor split (not new independent population). FIT-only explicit six-simplex encoding and contrastive task orientation; candidate set calibrated on separate actual actor groups (10 CAL) with observed paired-view labels; same actor known held inventories. On all1546 held known queries exact numerical rank set covers1537/1546 observed paired matches and123/132 actor groups, but selects88.27% candidates. Gap covers1525/1546 and123/132, volume81.47%; normalized gap1533/1546 and122/132, volume87.47%. These broad numeric sets are not facts or semantic target verification.
72 predeclared held queries from same actual sensor data. All tested interval lifts contain direct exact numerical set; guaranteed subset contained in reference. Cap8:
| Policy | fixed bulk exact set | top1-adaptive exact set | calibrated adaptive | adaptive nontrivial exact set | mean intrinsic bits adaptive vs bulk |
|---|---:|---:|---:|---:|---:|
|rank|52/72|12/72|72/72|60/72|567 vs1144|
|gap|56/72|10/72|71/72|37/72|662 vs1144|
|normalized gap|51/72|0/72|63/72|23/72|911 vs1144|
Cap4 adaptive improves rank14→31/72 and gap13→30/72, normalized1→3. Top1 stop is not calibrated set stop. Actual median numerical time cap8 adaptive78/101/159ms vs fixed bulk10–11ms, exact direct even faster. Significant intrinsic precision reduction, but practical bytes/latency tradeoffs and broad actual set sizes preclude default. No HKB/native execution or semantic claim.
