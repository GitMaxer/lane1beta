# M65 — bounded exact physical pair distances at real WISDM scale
Wave16 6358798, [WISDM source](https://doi.org/10.24432/C5HK59) CC BY4.0. M62 direct pair broadcast was killed on larger FIT view (exit137) during concurrent benchmarks. Bounded row tiles retain original subtraction, square and coordinate sum reduction order, not cancellation-prone dot-product identity. Tested float32/64 exact scores and tied argmin. Separate process real WISDM signature window0 vs window1 scores and argmin SHA:
|n|same scores + argmin|old peak KiB|bounded peak KiB|old / bounded CPU wall ms|
|---:|---|---:|---:|---:|
|128|exact|62316|33584|13.85/13.68|
|192|exact|103392|33488|20.03/19.46|
|306|exact|217072|33460|36.98/32.45|
|576|bounded only|--|33748|--/64.64|
|906|bounded only|--|44408|--/153.81|
At306 peak RSS ~6.49× lower, all original direct-score bytes equal, 906x906 bounded succeeds. Output remains O(N²); no hardware or whole organism energy claim. M62 subsequently completed. JSON M65_BOUNDED_DISTANCE_RESULTS.json.
