# HDC61 — exact conditional capacity admission and correlated-key falsification

144 panels, four independent seeds × three dimensions × two noise budgets × three loads × two key models; eight independently drawn traces per panel. Tiny exhaustive sign enumeration passes, including ties and duplicate codes. At nominal 5% union admission, iid worst-target admitted load vs Hoeffding:

| D | f | exact load | Hoeffding load | observed iid tie/error | correlated tie/error |
|---:|---:|---:|---:|---:|---:|
|512|0|23|17|14/736|632/736|
|512|10|19|14|7/608|500/608|
|1024|0|45|33|16/1024|928/1024|
|1024|20|38–39|28|13/1024|904/1024|
|4096|0|181|130–131|24/1024|984/1024|
|4096|81|153–154|110–111|14/1024|984/1024|

Half admission iid errors 0/4,000; double load errors 1,344/6,144. These are aggregate dependent queries from shared traces, not independent binomial confidence intervals. Conservative worst per-rival signal assumes all flips fall on its difference coordinates. Pair exact tail is conditional on iid independent random keys/coordinates, fixed pointer book/value assignments, fixed independent query mask. It is not a guarantee for correlated source paths, structured factorized banks, BPE, native features, learned embeddings or adversarial changes. Correlated 5%-flip-common-key sham fails even half admission. Exact union admits materially more than Hoeffding for independent keys; no production gate from this assumption alone. Model-specific capacity monitor and source proof remain separate; next steps test deterministic source-qualified independent addressing and empirical correlated domains. No native or semantic result.
