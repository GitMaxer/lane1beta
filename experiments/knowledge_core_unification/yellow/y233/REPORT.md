# Y233 — sample-level condition repair: useful compromise, not a universal winner

**Detached candidate.** 4 fresh seeds 10607/10613/10627/10631, 256/512D, cluster fractions 0/.55/.85 and noise .025/.05, fixed matched budgets16/24/40, 432 arms and 62,208 held 1/2/8-hop queries. One focused nested design test. At each budget/cluster aggregate 16 worlds = 2,304 held paths. Strict held relative error <1e-3; no target data in design.

| Pool/budget | random correct/wrong/refused | D only | hybrid |
|---|---|---|---|
|0/16|1166/650/488|1478/296/530|1375/428/501|
|0/24|1511/296/497|1559/198/547|1563/244/497|
|0/40|1690/106/508|1672/73/559|1688/116/500|
|.55/16|632/1197/475|1451/335/518|1287/541/476|
|.55/24|1241/593/470|1588/174/542|1511/324/469|
|.55/40|1561/275/468|1672/80/552|1654/175/475|
|.85/16|15/989/1300|1417/466/421|1289/601/414|
|.85/24|82/1331/891|1601/280/423|1479/413/412|
|.85/40|386/1491/427|1731/140/433|1696/178/430|

Hybrid makes 7.3/10.7/18.5 mean D repairs at severe clustering rather than selecting all 16/24/40 by D, greatly outperforming random. Its condition ≈8.5/7.8/8.3 vs random1875/1058/426 and D4.1/3.9/5.5. However, D-only is consistently more precise under severe/moderate clustering; at isotropic/40 random offers higher correct coverage, D lowers accepted errors. Hybrid isn't a universal replacement and should not be default; use geometry-aware acquisition and explicit uncertainty policy rather than silently loosening support. [Raw outcomes](results.json), [protocol](PLAN.md). No native activation.
