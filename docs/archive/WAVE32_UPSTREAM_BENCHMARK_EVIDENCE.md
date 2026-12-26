# Engineering benchmark evidence

Source commit: `fa8c847d232228b4308edfec57960e6b8972ad55`.
[GitHub Actions run 52003708932](https://github.com/GitMaxer/lane1beta/actions/runs/52003708932).
Artifact ID 17933751856; ZIP SHA-256 c998ee232ca7a5922b21f1d8429c466884924c4c420d3a514cabec3845774b2c.

CPU synthetic microbenchmark, PyTorch 2.16.0+cpu, Linux x86_64, one thread,
seed 42, budget 4096, q=.95, three warmups and twenty measured calls per arm.
Exact quantile equality checked before timing each configuration.

| Side | Layout | Legacy median ms | Candidate median ms | Speedup |
|---:|---|---:|---:|---:|
| 512 | contiguous | .1067595 | .1077865 | .99047 |
| 512 | transpose | .3044725 | .184419 | 1.65098 |
| 2048 | contiguous | .127929 | .128575 | .99498 |
| 2048 | transpose | 4.7966095 | .20385 | 23.53009 |
| 4096 | contiguous | .1262455 | .127543 | .98983 |
| 4096 | transpose | 48.4629155 | .2017115 | 240.25856 |

Both configured CI workflows succeeded. This is a single runner's
microbenchmark, not a native organism speedup, memory measurement, GPU
benchmark, or proof of general equivalence. No release authorization.
Next: repeat across runners, vary mask density and layout, and measure
native call frequency before estimating end-to-end benefit.
