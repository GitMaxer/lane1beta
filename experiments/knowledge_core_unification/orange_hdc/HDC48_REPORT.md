# HDC48 — qualified source group retention trades off rare memory and current access explicitly

12 fresh native disposable SBC stream panels ×3 policies ×2048 stores =73,728 actual native DHT store calls, all capacity and graph/bucket/concept checks, stale window refused on each subsequent write. 128 rare and 128 last-qualified queries per workload/arm. Synthetic source-current boolean is provided by generator, **not actual source authentication**. Unqualified claims form one bounded bucket; policy can refuse unqualified registration if no safe victim, not fabricate an ID. Unit tests cover refusal and cap separately; zero refused in these large workloads because redundant victims existed.

| Workload | FIFO rare origin/group | Naive stratified rare origin/group | Qualified rare origin/group | FIFO recent origin | Naive recent origin | Qualified recent origin |
|---|---:|---:|---:|---:|---:|---:|
|Clean long-tail|0/9|128/128|128/128|128|108|128|
|Churn >capacity|0/0|22/78|21/73|128|86|128|
|Unqualified flood|0/2|20/98|128/128|128|27|128|

Counts /128. Under flood stock retained815/1024 unqualified rows summed across owners, naive stratified899/1024, qualified64/1024 (16 each), and 181 qualified groups vs55 stock. Churn exceeds group capacity; reported 3232 floor-pressure evictions, cannot keep every rare group despite improved group coverage. Store CPU total per four clean panels3.18s FIFO/5.68s qualified; flood2.62s/3.37s, memory/latency cost not free. Both clean and flood retain all rare plus latest qualified queries under our deliberately favorable explicit-source fixture. Important negative: naive stratification with untrusted labels makes the flood worse, and group scarcity cannot override physical recency automatically. Preserve initial cap test failures and corrected cap semantics. Candidate **planner only**, real source qualification, live replay/DHT link cleanup, independent physical workload and bounded current-state transaction admission required before native policy promotion. No facts erased, no actual organism training or energy claim.
