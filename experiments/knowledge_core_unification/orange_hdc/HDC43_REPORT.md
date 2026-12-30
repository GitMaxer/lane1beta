# HDC43 — stored teacher-row preservation and dynamic free-feature drift are distinct

Independent SHA-pinned reanalysis of completed native HDC06 8921/8923, six arms, no new training. 36 actual old-A query trajectories and 134 scored B write receipts (per-write count of prior positive teacher-row margins that cease to be positive; a repeated row may be counted multiple times, not unique lost facts).

| Seed | Arm | Scored B writes | Positive loss events | Writes with loss | Applied W norm sum | Median same-source A6→B3 cosine | Median B3 residual outside A6 TRAIN span |
|---|---|---:|---:|---:|---:|---:|---:|
|8921|raw|22|39|13|1.1227|.8494|.5106|
|8921|shared|22|45|15|1.2560|.8491|.5118|
|8921|typed|21|6|5|.9865|.8445|.5303|
|8923|raw|23|33|17|1.2441|.8420|.4937|
|8923|shared|23|37|11|1.1912|.8562|.4812|
|8923|typed|23|3|3|.8566|.8540|.5113|

The typed mapping sharply reduces historical positive-loss events (9 vs 72 raw/82 shared) but still only 3/12 actual free A retained. Each old A feature has shifted considerably; around half its current norm lies outside the old A6 four-train-source onset span. Seed8923 all 6 previously correct A now emit newly trained B entities; their B3 feature cosine with actual new winner's B TRAIN prototype .678–.688. Seed8921 loses an old identity group to eventful immediate EOS. The physiological and W changes are coupled; actual W tensors were not archived, and the score receipts alone cannot establish counterfactual owner×W causality. HDC24 already captures fresh A training witnesses before *each* B lesson, not just once, and HDC30 phase comparison addresses immediate EOS. If they fail, behavior-gated source transaction with exact rollback (reuse existing Orange behavior transaction components) is next; do not broaden held calibration or claim retention based on archived margin counts alone.
