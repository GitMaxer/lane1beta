# Y224 — verified closed-batch HKB read

**Detached candidate, opt-in.** Three independent seeds 9743/9767/9781, each 48 independently source-backed held states, real HKB `Memory.acquire` at 256D/512D, 30 measured panels. Stock `Memory.recover` and batch compared on 2,046 ordered requests (1,955 recovered and 91 missing), including repetitions, at exact Python field equality. Each recovered facet and level also checked against the independently generated source observations. Five focused tests passed, including revision/revoke/restore, corruption of a non-target page and an owner epoch change during a batch. No persistent value cache, one whole-generation integrity check per nonempty batch. The last epoch check refuses the entire response when a concurrent source update is observed; no claim of arbitrary multi-writer atomicity.

| Width | Requests | Aggregate stock/batch time ratio (3 seeds) | Median stock / batch ms |
|---|---:|---:|---:|
|256|1|0.99×|6.37 / 6.09|
|256|4|1.39×|23.36 / 18.72|
|256|16|3.83×|99.93 / 25.44|
|256|64|15.01×|412.64 / 26.67|
|256|256|64.77×|1,756.18 / 25.71|
|512|1|1.09×|34.99 / 32.20|
|512|4|1.93×|127.03 / 64.58|
|512|16|7.59×|512.14 / 67.27|
|512|64|28.45×|1,934.53 / 70.15|
|512|256|120.66×|8,041.64 / 67.94|

CPU Python 3.12.16/NumPy 2.3.5, single BLAS thread, 3 timing replicates; measurements include source/generation validation, original page solve and requested field materialization. At n=256 peak traced allocation ratio 0.80/0.94 relative to stock at 256D/512D (not total RSS or persistent memory). A closed batch reuses page solves, increasingly so at repeated queries; these speedups are **not** per-single-read or native-model speedups. No authority from geometric output. [Raw results](results.json), [protocol](PLAN.md).

Reproduce `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.yellow.y224.bench --out results.json` from repository with existing UKC/Atlas import paths as in Wave14 smoke.
