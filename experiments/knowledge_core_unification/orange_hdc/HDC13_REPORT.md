# HDC13 — source-bounded resonator factor proposals

Primary references [Frady et al.](https://arxiv.org/abs/2007.03748), [2026 cleanup comparative study](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1793314/full), [Renner et al. neuromorphic hierarchy](https://www.nature.com/articles/s42256-024-00848-0). Coupled resonator factorization can converge spuriously or fail; unlike HDC03 verified known-key peeling, here multiple factors are unknown. Our independent experiment uses opaque SHA tuple commitment only to validate a proposed complete factor tuple, not reveal it. A known authority domain may reduce each role's possible symbols before data generation; no answer-derived filtering. This is a controlled synthetic compositional benchmark, not an actual improvement to Lane language or autonomous reasoning.

64 panels, 256 problems, each paired over full vs predeclared half domains and 5 cleanup rules: 2,560 factorization attempts, 64 sweeps each maximum. Fixed codebooks, equal sweep budgets, domain half chosen independently before true factor. No false verified out of all trials plus 320 wrong-commitment and 320 absent-commitment negatives. Missing source commitment returns zero sweeps; wrong proof exhausts/refuses. All candidates retained only when commitment matches; source verification isn't independent factual truth.

| factors | rule | full verified /128 | half-domain verified /128 | average sweeps full→half |
|---:|---|---:|---:|---:|
|3|sign|122|128|12.36→2.49|
|3|restart sign|125|128|10.92→2.48|
|3|softmax|66|109|33.12→11.01|
|3|ReLU|87|119|23.20→6.18|
|3|mixed restarts|122|128|11.33→2.48|
|4|sign|52|100|48.38→26.44|
|4|restart sign|49|104|49.62→24.64|
|4|softmax|12|50|59.51→40.76|
|4|ReLU|21|65|54.86→33.83|
|4|mixed restarts|46|98|49.31→25.50|

Source constraint improves capacity and lowers convergence cost, with 4-factor search still incomplete. No broad win for mixed nonlinear restarts; fixed sign is better than tested softmax20/ReLU on this particular parameterization, consistent with the literature warning that coupled cleanup differs by representation/parameters. Verification and search domain restrictions complement, rather than replace, exact multidimensional source admission. Use only as uncertain candidate search when actual admissible factor domains are available; no integration into current decoder or proof from geometric reconstruction score alone.
