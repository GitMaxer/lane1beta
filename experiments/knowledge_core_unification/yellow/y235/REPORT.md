# Y235 — robust learned fit keeps original source gates

**Detached candidate.** 6 fresh seeds 10831/10837/10847/10853/10859/10861 × 256/512D × four observation regimes × stock/robust = 96 model arms, 13,824 independent held 1/2/8-hop queries; actual external fit/validation source pairs, unchanged Θ, full original unweighted certification gates. 3/3 tests include retained all source rows, revocation invalidation, exact clean fit and refusal of genuine mixed relations.

| Noise | Stock correct/wrong/refused | Robust correct/wrong/refused | Admitted role/world certificates stock→robust (24 each) |
|---|---|---|---:|
|Isotropic|1417/4/307|1419/3/306|24→24|
|Heteroskedastic|887/579/262|886/475/367|24→23|
|10% gross errors|1/95/1632|95/1/1632|2→2|
|Mixed incompatible relation|0/0/1728|0/0/1728|0→0|

The gross-error improvement is large **within only two admitted role/world certificates**, not broad robust admission; all remaining unqualified responses still refuse. Heteroskedastic improves wrong count mainly through additional refusal (not higher correct coverage). Isotropic near parity. In the mixed genuine relation control both refuse all paths; no majority source promoted to fact. All fit rows retained: Huber-like weights affect only predictive matrix estimation, not source authority. Some heteroskedastic fits did not converge to strict 1e-9 but met bounded 1e-6 outer tolerance; no universal optimum claim. Mean acquisition+certification CPU ~34–37ms per owner. Keep opt-in and test further source conditions. [Raw panels](results.json), [protocol](PLAN.md). No native activation.
