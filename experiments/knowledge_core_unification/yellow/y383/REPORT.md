# Y383 — exact Y382 comparator attenuation, no new physical ticks

All 3 raw payload SHA-256 values match published Y382 manifests. Across 72 matched query pairs and 576 paired physical observations (1,152 already counted Y382 ticks), comparator replay `spike=(V>theta)&eligible` matches all 294,912 keyed+shuffled active-cell readings. No latch mismatch. At both first current events (same offset for each of 36 pairs/snapshot):

| Snapshot | Common eligible cells | Both supra | Both sub | Comparator sign crossed | Actual spike differing |
|---|---:|---:|---:|---:|---:|
| Initial unshifted | 9,216 | 8,696 | 435 | 85 | 85 |
| Trained calibrated | 9,108 | 133 | 8,968 | 7 | 7 |

Initial 94.36% common-eligible cells are supra in both conditions; trained 98.46% sub in both. First-event centered basal distance .58453/.59186 initial/trained, but somatic voltage .54741/.00273; after threshold margin .54741/.00265. Thus initial information survives voltage geometry but is quantized by saturation; trained information is attenuated already before comparator. Across the complete eight ticks, sign crossings among common eligible total85/37,734 and146/72,761; no output latch loss. 62 later trained spike differences involve different eligibility. Zero-input current event ticks108/168. Neither a scalar global threshold change nor counting endogenous events addresses trained upstream loss.

Next: mass-preserving local allocation of the already existing uniform tonic somatic current, based solely on physical basal activity, with equal-histogram shuffled allocation control. The mechanism adds no net current and does not bypass the native comparator; qualification must measure physical downstream identity and actual spike dose. Compare with baseline, wrong and zero input, preserve current receipt authority. This is a separate hypothesis, not a result of Y383.
