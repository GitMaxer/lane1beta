# HDC66 — load-balanced full-vocabulary Walsh source pointer shards

24 complete matched panels, 12,288 probes across four arms, four seeds, 64/128 shards, 0.8/1.0/1.2 nominal occupancy. Exact int16 counters, 6,656B shared V50257 book, 524,288/1,048,576B counters, explicit source revision digest and tombstones; independently supplied source payload is still required. Conditional cap68–69 from conservative worst Hamming distance Hoeffding, not a practical universal capacity threshold for deterministic source keys.

| load | placement | cap | accepted/attempted | verified / all 1024 probes | max occupancy |
|---:|---|---|---:|---:|---:|
|.8|first|off|42235/42235|1024|71–79|
|.8|first|on|42143/42235|1023|68–69|
|.8|two|off/on each|42235/42235|1024|56–58|
|1.0|first|off|52800/52800|1023|87–96|
|1.0|first|on|50261/52800|960|68–69|
|1.0|two|off|52800/52800|1024|70–71|
|1.0|two|on|52526/52800|1018|68–69|
|1.2|first|off|63357/63357|1019|102–115|
|1.2|first|on|52599/63357|863|68–69|
|1.2|two|off|63357/63357|1021|83–85|
|1.2|two|on|52800/63357|841|68–69|

Zero wrong verified candidates, 6,144 stale revision refusals, every probe competes with all 50,257. Two choices materially balances loads; strict conservative cap reduces admission/verified recall at higher loads, so not recommended automatic production rule. Queries include refused IDs, not survivor-only. Source digest verifies known pointer candidate but neither authority nor general semantic retrieval. Full explicit source directory minimum 44B/active before key/object/tombstone overhead; direct exact pointer lower bound2B/active and simpler. Thus storage advantage only relative to dense HDC book, not direct catalog. HDC67 independently verifies relocation; HDC69 equal-cell damage against exact direct replicas.
