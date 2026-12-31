# M347 source-local path lease renewal

Owner-scoped lease constructed only from current verified query; records all visited subject dependencies (including observed-empty, uncertain and unobserved, deterministic frontier cap). Same current path receipt can be reissued under new owner pin only when every dependency and policy is unchanged. No hostile in-process mutation guarantee. New or changed dependency requires fresh query; all stale global pins refused.

Three actual OEWN 96-query panels, each four source acquisitions and four retractions. 2,260/2,304 unchanged path receipts renewed exactly versus fresh current query, 44/44 affected leases refused and re-created, 2,304/2,304 old owner pin refused and current oracle exact. Renewal read cost .0233 s total vs .1612 s fresh all paths, but this excludes affected lease rebuilding and opening; not apples-to-apples whole workload acceleration. Optional trust-scoped optimization, no default.
