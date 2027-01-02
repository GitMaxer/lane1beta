# G06 — Budgeted repeated C reading with exact unseen-zone certificates

`refine` consumes the existing authoritative ZAP zone order and reads an explicit bounded prefix in successive blocks, merging only compatible same-session results. It stops early only when the existing exact unseen-zone upper-bound certificate proves top-k over all activated zones. Budget exhaustion returns an explicitly uncertified candidate/no result; it is not admitted by G05 native selection. No graph search, new ZAP policy, source writes or invented negative facts.

3/3 tests: favorable early certificate and exact result, uniform negative control/refusal, foreign cue and unauthorized zone-order refusal. 1,296/1,296 exact top-k decisions in 512-page controlled native-component banks (three seeds, 4/8/16 zones; all arms identical threshold/geometry and stock nonadaptive ZAP activation). Important controls:

| Activation / k | Early certificate | Half-zone budget certified | Median payload vs full | Median CPU speed vs full |
| --- | ---: | ---: | ---: | ---: |
| uniform / 1 | 0/216 | 0/216 | 2.91× | 0.51× |
| uniform / 2 | 0/216 | 0/216 | 1.11× | 0.79× |
| random energy / 1 | 181/216 | 103/216 | 1.51× | 0.90× |
| random energy / 2 | 0/216 | 0/216 | 1.24× | 0.75× |
| constructed target-high / 1 | 216/216 | 216/216 | 0.13× | 5.71× |
| constructed target-high / 2 | 0/216 | 0/216 | 1.22× | 0.70× |

**Do not make serial zone refinement the default.** Each stage starts with its local incumbent rather than the previous global bound, so it can spend more payload work even when fewer zones are visited. The favorable regime is deliberately constructed (true target's zone high-energy), not learned physiological utility. Full progressive read is the stronger default in other measured regimes. Next step: source-qualified carry-forward of the global incumbent, exact tie and partial-read controls. No physical HKB/network I/O or native evidence.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_refinement -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_refinement
```
