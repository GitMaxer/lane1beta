# Wave A12 | real hierarchical partial text knowledge

Same educational public 20NG corpus SHA8f1b2514…95610 and source/sanitization/date split as A10, no raw post deliverables or identity claims. A10 experiment source dependency8153460f. Three fixed fresh rotations389/397/401; wholly unseen coarse TEST comp/talk/rec respectively, separate singleton validation alt/soc/alt. Three remaining known multi groups each assign unknown-leaf validation and disjoint unknown-leaf test plus rare64 class. All remaining known classes old300 each, exact total train1692/1992/1992. Independent known calibration up to150/class from official train remainder, unknown validation from separate train categories. No group identity ever supplied at query; only learned coarse prediction, and supplied category-prefix ancestry from train labels (not discovered knowledge). Official test 5952/5750/5827 rows. Same old-trained hash4096 IDF. Coarse and leaf confidence separately calibrated, leaf must agree with accepted coarse; both unknown types separately gated for leaf validation. Conditional leaf prototype limits candidate scoring to predicted group, never actual query group; singleton margin zero rather than automatic acceptance.

| mean metric | flat logistic | flat SVM | direct coarse + logistic | direct coarse + conditional |
|---|---:|---:|---:|---:|
| leaf macro F1 | .31220 | .30306 | .31045 | .31578 |
| rare F1 | .12748 | .10983 | .13136 | .15004 |
| old F1 | .41128 | .40683 | .40582 | .40430 |
| known leaf coverage | .25729 | .24222 | .27223 | .27233 |
| known group coverage (incl novel leaf) | .20967 | .19655 | .23176 | .23176 |
| correct group accepted (incl novel leaf) | .19552 | .18293 | .21740 | .21740 |
| incorrect group accepted (incl novel leaf) | .01415 | .01361 | .01435 | .01435 |
| unknown leaf correctly coarse-accepted | .05329 | .04287 | .08103 | .08103 |
| unknown leaf correct coarse **AND leaf refused** | .00000 | .00150 | .01137 | .00688 |
| unknown leaf false leaf accept | .07263 | .06250 | .08901 | .09082 |
| wholly unknown coarse false coarse accept | .05235 | .05126 | .05711 | .05711 |
| wholly unknown coarse false leaf accept | .05235 | .05082 | .05471 | .05039 |
| all-group coverage | .16659 | .15672 | .18389 | .18389 |
| all-leaf coverage | .16563 | .15513 | .17714 | .17640 |
| same-stage flat old accepted correct retained | 1891/1891 | 1722/1891 | 1657/1891 | 1634/1891 |

Direct coarse model modestly improves group detection, yet actual hierarchical partial acceptance is tiny and does not generalize across rotations: direct logistic0/0/.0341 and conditional0/.0009/.0197. Direct conditional rare F1 improves .1275→.1500 while old and unknown metrics worsen. Confidence and separate validation constraints do not solve leaf overcommitment even with direct group learning, particularly under different unfamiliar group distributions (validation singleton vs heldout multi explicitly fixed). No useful broad claim of hierarchical knowledge from supplied prefixes; no forced leaf, no hidden label/facet. Need genuinely learned semantic evidence and separately robust stopping criteria, not favorable heldout threshold changes. Exact leaf accepted always implies accepted correct-consistent predicted group, not proof actual correctness. All under2MiB numeric payload .317MB flat, .481MB direct logistic, .514MB direct conditional; measured component scoring ~4/7.6/16.6ms batch, excludes shared feature transform and policy decision overhead; no full latency claim. Focused3/3 tests PASS, internal5.150s, peak294200KiB/external sampled291900KiB, one thread. HOLD, no default/native/public action.
