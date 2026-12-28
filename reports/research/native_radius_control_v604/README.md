# V604 — Bounded supported-column norm expansion versus OOD intrusion
Two actual independent consistent-trained seeds 6041 and 6043, each ten native stores/95 learning ticks. 26 eventful captured feature rows each, 396 physical capture ticks total, archive exact verification. Five matched full-vocabulary arms per owner (stock plus four radius caps), 18 independent free questions per arm (12 known revised/stable facts in two new wordings, 6 entirely unobserved elements). Total 180 actual free generations/1,479 physical ticks. No unsupported column changed; supported projection solves a convex cap constraint, only restores at least original norm and no extra unused null-space energy. Original cap1 global dual multipliers also imply minimum common growth to permit zero margin at least 1.1311 (6041) /1.3116 (6043), finite observed-row claim only.

| Radius cap | Seed 6041 certified max observed margin (lower approx) | Seed 6043 | Known correct /24 | Unobserved source-symbol intrusion /12 |
|---|---:|---:|---:|---:|
| Stock | — | — | 0 | 0 |
| 1.00 | -0.284393 | -0.623598 | 0 | 0 |
| 1.25 | +0.128666 | -0.123345 | 1 | 6 |
| 1.50 | +0.245582 | +0.212609 | 7 | 12 |
| 2.00 | +0.416223 | +0.411667 | 7 | 12 |

Neither cap1 nor cap1.25 reliably achieves a positive observed uniform margin across seeds. At cap1.5, 6/12 known answers correct on seed6043, 1/12 on seed6041. Yet all 12 unobserved elements at cap1.5/2 are answered with a known source symbol and none correctly. At cap1/1.25, 6043 emits obsolete U on unobserved cases (not counted as current-source intrusion). Thus bounded radius growth can solve the mathematical training obstruction and partially help free generation, but creates unacceptable collateral behavior. Do not activate. V608 tests preserving real unlabeled background logits on disjoint training prompts, not artificially treating test cases as training.

6043 first process killed with exit 137 after stock and cap1; original partial receipts and feature archive retained explicitly under interrupted_attempt. The completed rerun uses the same seed and fresh matched arms; the interrupted attempt is excluded from all counts. Exact current-main 66bd740a detached overlay: 302 expanded tests (includes adjacent V607/V608). Actual benchmark on research receiver, no production defaults modified.
