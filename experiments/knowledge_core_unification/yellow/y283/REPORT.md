# Y283 — page-local stable transition moments, exact source semantics

Y281 source leaf tree recomputed only path-local moments but stored two rank×rank matrices and means per source/node. Y283 stores source projected event pairs in bounded 32-source pages, with stable centered moments on pages and ancestors. On replacement/revocation, rebuild only affected page from its active projected rows, then path aggregates; same source registry and issued-plan gate, distinct page-version root. Full native observation arrays remain external, source receipt digest and generation preserved. No automatic native write or deletion.

Real Y279 archived source cohorts: same fixed basis, same eight fit entities per gain, same lifecycle operations and independent batch refit. 90 edits, 180 protected role-root checks, nine stale plans refused; 829,440 coordinate comparisons, maximum full predicted-coordinate difference 7.29e−17. Predictive gate remains negative as Y281; this is an engineering optimization, not a new acquisition efficacy result.

## Separately repeated projected-shape benchmark (not independent native observations)

| Sources | Leaf numeric arrays | Page numeric arrays (incl rows) | Leaf update+compile | Page update+compile | Direct projected refit |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,358,656 B | 204,160 B (91.34% less) | 0.334 ms | 0.263 ms | 0.196 ms |
| 4,096 | 9,436,544 B | 818,560 B (91.33% less) | 0.391 ms | 0.319 ms | 0.445 ms |
| 16,384 | 37,748,096 B | 3,276,160 B (91.32% less) | 0.438 ms | 0.379 ms | 1.501 ms |
| 32,768 | 75,496,832 B | 6,552,960 B (91.32% less) | 0.560 ms | 0.428 ms | 3.181 ms |

At 32,768 replicated source shapes: 75.50 MB→6.55 MB numerical arrays (−91.32%) including projected source rows and moments, vs direct rows 4.19 MB. Update plus compile 0.428 ms vs leaf 0.560 ms and direct 3.181 ms (7.43× vs strong direct baseline). Same-run checks max plan parameter delta 6.47e−15. At small sizes direct rebuild can remain faster. Page size fixed32, two unit tests plus existing Y281 lifecycle tests; numeric bytes count unique arrays, not Python objects or raw external source evidence. No whole-organism acceleration. [Actual and scale measurements](results.json), [implementation](paged.py), [tests](test_paged.py).
