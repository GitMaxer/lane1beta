# Wave 10 — final transfer and branch cleanup audit

Live snapshot of GitMaxer/lane1beta, 30 December 2026 UTC. Common `ee90b014e7483575809a9a0e7e0eca1262861e46`; main `3d230e2ccb419d8a165e19933b7151db8dc1cfb9`. **25 open PRs, 35 open issues, 103 live branch refs**. All branch head SHAs independently queried and every open PR head/base branch confirmed by the live REST pull collection. Current receiver branch tip and PR-reported historic base SHA are distinct fields in the accompanying JSON ledger. Tree comparisons use the parent-relative merge base of the live branch heads; only repository tree metadata and exact Git blob identity are read.

## PR disposition

Closed transfer-only (unmerged, not promoted): #85 `707090ac`, #89 `b4c8a790`, #96 `d95d3d9`. Confirmed closed through live PR metadata.

Remaining PRs: S/R/U = exact same-path research blob / exact relocated blob / missing or different research path; W = absent/different workflow. Research blob equality does not imply any scientific gate, runtime activation or valid completed historical stack.

| PR | Current head | S/R/U | W | Disposition |
|---|---|---:|---:|---|
| #71 | `39a40acf` | 0/1/8 | 1 | HOLD — Updated native research, detached diagnostic only |
| #83 | `7a653b47` | 10/0/0 | 0 | HOLD — 10/10 exact, independent 3191 native replication pending |
| #70 | `b5831773` | 0/59/1 | 2 | HOLD — 59/60 vendored; original README differs, workflows held |
| #67 | `d8c0bab7` | 0/0/14 | 1 | HOLD — Partial or unqualified; preserve |
| #64 | `3644cf1c` | 0/0/9 | 1 | HOLD — Partial or unqualified; preserve |
| #65 | `af21c8cc` | 27/22/2856 | 0 | HOLD — Partial or unqualified; preserve |
| #66 | `0faf7f3e` | 0/9/32 | 3 | HOLD — Partial or unqualified; preserve |
| #69 | `07c9b5cf` | 13/1/5 | 1 | HOLD — Partial or unqualified; preserve |
| #63 | `5c56509b` | 0/1/658 | 0 | HOLD — Partial or unqualified; preserve |
| #61 | `7a2d85d2` | 0/46/0 | 3 | HOLD — Vendored exact, historical stack/workflows not merged |
| #62 | `cc987b2c` | 0/0/9 | 1 | HOLD — Partial or unqualified; preserve |
| #60 | `158886f4` | 0/28/0 | 3 | HOLD — Vendored exact, historical stack/workflows not merged |
| #59 | `410ec1f7` | 0/0/11 | 1 | HOLD — Partial or unqualified; preserve |
| #58 | `93ccadfe` | 0/17/0 | 1 | HOLD — Vendored exact, historical stack/workflows not merged |
| #50 | `62032ffa` | 0/0/10 | 1 | HOLD — Partial or unqualified; preserve |
| #57 | `5f1a1c45` | 0/13/0 | 1 | HOLD — Vendored exact, historical stack/workflows not merged |
| #56 | `b8c54fa9` | 0/6/0 | 1 | HOLD — Vendored exact, historical stack/workflows not merged |
| #52 | `869e86f0` | 0/0/6 | 1 | HOLD — Partial or unqualified; preserve |
| #55 | `01567082` | 0/8/0 | 1 | HOLD — Vendored exact, historical stack/workflows not merged |
| #54 | `a54ee8d3` | 0/0/4 | 1 | HOLD — Partial or unqualified; preserve |
| #53 | `ce9d49dd` | 0/0/4 | 1 | HOLD — Partial or unqualified; preserve |
| #48 | `1f6c6ff2` | 0/0/16 | 1 | HOLD — Partial or unqualified; preserve |
| #46 | `72c9b907` | 2/0/3 | 1 | HOLD — Partial or unqualified; preserve |
| #45 | `b2fbf27b` | 0/0/37 | 1 | HOLD — Partial or unqualified; preserve |
| #47 | `264dadfb` | 0/0/13 | 3 | HOLD — Partial or unqualified; preserve |

#83 exact head PR syntax and Tests/UKC smoke successful (runs 52627458941, 52627458818, 52627458787); no native independent-seed replication result or workflow observed. #82 remains open. Do not equate exact harness transfer with achieving its science objective.

## Cleanup candidates

Exactly seven zero-unique-commit refs: **six strict ancestors and one exact-main alias**. No open PR head or base references these names. Parent-relative counts verified for the exact live SHA, not inferred from similar trees.

| Branch | Exact head | Receiver | Unique / receiver-only |
|---|---|---|---:|
| dot/verified-next-integration-20261229 | `3d230e2ccb419d8a165e19933b7151db8dc1cfb9` | main | 0/0 |
| dot/verified-overnight-integration-20261229 | `c6e3abbd86e6c25e02516b6f3d1fc92c2b45c5b7` | main | 0/1 |
| exp/multidimensional-source-lineage | `99df7396ffedab69ca065cd21e389512590b5a50` | multidimensional | 0/19 |
| research/zano-rfc17-18-multidimensional | `9eaf6be5118d93a0ab826393e6731f87fac44f44` | multidimensional | 0/19 |
| research/zano-rfc19-multidimensional | `fa740cac30f121e9700048cb9cb7333c0ad920a5` | multidimensional | 0/16 |
| research/zano-rfc20-multidimensional | `09fb1183002692e64ccc65370a731e767155abae` | multidimensional | 0/15 |
| research/zano-rfc21-multidimensional | `3d5147b9e10895041c5d7e5edf8f35dd8a3ac658` | multidimensional | 0/10 |

No deletion performed. No authenticated deletion transport established. Re-read all seven live refs and open PR head/base names immediately before any separately authorized delete. Preserve all remaining branches, including original research refs with divergent history despite precise copied blobs. Ask-to-Test independent, never a cleanup target.

## Issues

All 35 open issues retain unresolved acceptance or ongoing responsibilities. #101 event recovery/duration; #93/#87 autonomous learned release; #80/#82 source-qualified native retention and independent replication; #40/#44/#37/#29 continual native role and CA3 acquisition; #72/#77/#79/#84/#88/#94 prospective semantic operator/physical qualification. #25 trainer and #17/#18/#24/#26/#27/#28/#31/#33/#34/#35/#36/#38/#39/#42/#43/#49/#51/#68 engineering or research residuals remain. #22 is the independently maintained test ledger. No further completed issue or complete transfer-only PR identified.

Live branch changes since Wave 9 snapshot: common ee90b014; Blue 173efbc2, Orange 482a7b7f, Yellow 818e809a, Ask-to-Test b30c3bef. These are new research heads, not already promoted or deletion candidates. The JSON ledger pins all 103 exact SHAs and all 25 open PR counts.
