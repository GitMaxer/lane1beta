# HDC47 — rare source-group retention sharply reduces FIFO forgetting in a disposable DHT

4 fresh streams ×2048 actual native SBC DHT writes ×3 arms =24,576 stores (plus stale-probe writes). Capacity256, explicit observed group tags and synthetic correlated codes, no physiological/semantic authority. All 12 owners passed resident/bucket/graph/concept integrity and post-eviction stale-window refusal. Exact read-only bitmap queries on 128 early rare and 128 recent episodes per arm:

| Policy | Rare original top5 | Rare group top5 | Recent original top5 | Recent group top5 | Retained group count (4 seeds) |
|---|---:|---:|---:|---:|---|
|Stock FIFO|0/128|13/128|128/128|128/128|21,19,20,17|
|Salience (recent16)|15/128|65/128|71/128|122/128|32,29,31,34|
|Stratified (recent16)|123/128|128/128|109/128|128/128|48,48,48,48|

Original resident/hit match in this explicit query panel. Stratification trades 19 recent origin hits for 123 rare originals and preserves all 48 *observed* groups. Store durations vary 1.6–2.9s per 2048 vs FIFO1.1–2.1s, not a free performance change. No external source authentication or guarantee that synthetic groups correspond to real knowledge. Native `_evict_episode` used only in isolated disposable owner; actual replay buffer, source registry, checkpoint and main remain untouched. Very promising for a **reviewed retention planner**, but must stress many groups, recency budgets, source qualification and unqualified-tag flooding before adoption; never protect arbitrary unverified group claims as facts. HDC48 tests those failure modes.
