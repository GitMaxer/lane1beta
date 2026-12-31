# Y228 — exact-ranking refinement on current Wave15A

**Detached candidate**, built on actual shared 85c89ff `SealedMemory`, `bounded_search`, Y227 triangle plans. 3 new seeds 10079/10091/10093, 96 independently observed held states per seed, both widths, 72 queries with clean/noisier mixtures and two margin settings. All 72 exposed exact stock SVD hit sequences/distances, statuses, candidate addresses, evidence proof and tie counts match Wave15A bounded search (50 candidate-only, 22 ambiguous). No identity/answer in query. Four focused tests include novel soft mixtures, exact same content at distinct identities/pages, top-1 tie refusal, missing/no-overlap/budget, corrupted layout plan fallback and current owner revocation. Numerical bound uses real-coordinate residual argument with engineering roundoff margin; not a universal formal FP proof. Exact fallback handles any uncertain intervals.

| Width | Wave15A exact page solves | Y228 approximate pages / exact refinements | Aggregate old/new ms | Queries faster |
|---|---:|---:|---:|---:|
|256|272|272 / 128|1,674.70 → 1,372.29 (1.22×)|34/36|
|512|140|140 / 94|4,226.88 → 3,663.75 (1.15×)|28/36|

Original exact coverage lower bound remains in both. End-to-end gain is modest; SVD calls reduced 52.9%/32.9%, no new false unique candidate. In dense near-tie regions refinement can cost more than stock (10/72 queries slower). Compiling all plans costs ~24ms/~50ms per 96-slot owner and ~97KB/~208KB (additional, no change to authoritative backing M). Default-off; for small or highly ambiguous workloads prefer stock. [Raw panel](results.json), [derivation](PLAN.md).
