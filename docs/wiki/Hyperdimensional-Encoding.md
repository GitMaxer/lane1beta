# Hyperdimensional encoding · VSA and adaptive zoning

> **Research snapshot:** 1 January 2027 · Lane 1 Beta / SDO Lab. Experimental status is tied to the cited revision, not the moving branch head.

## Representation and control are different variables

The central research design separates the canonical geometric state (h) from a zone activation pattern (g). In the NKB implementation, h contains 64 real coordinates partitioned into three local role fields, initially 24 object, 24 relation and 16 context coordinates. Other even partitions can be tested without changing the total width. Neither the baseline random projection nor an arbitrary 64D vector automatically has this semantic layout.

Role-local harmonic transforms provide reversible quarter turns within two-coordinate planes. Known-partner binding can preserve role or order information; compact interaction sketches need not be invertible. Superposition, rotations and permutations work on geometry, while g selects eligible zones and computational budget without rewriting h.

## C, B and their comparison

| Scheme | Principle |
|---|---|
| A | Embedded zoning in the representation |
| B | Independent zone activation with shared hypervector |
| C | Factorized or coupled role fields with separate activation |

The [Blue experiment](https://github.com/GitMaxer/lane1beta/blob/6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2/experiments/knowledge_core_unification/blue_zone_activation/REPORT_RU.md) compared these alternatives at equal geometric budgets. It reported previously correct retention of 86.3%, 92.1% and 97.9% respectively in its controlled geometry panel. C restored roles on 6,912/6,912 noisy trials, yet B led the separate two-seed native training panel at 54/119 compared with C at 48/119. The findings support separate geometric capacity and physical readout tests; they do not establish C as a universal native winner.

## Interaction operators

NKB uses an interchangeable pair interface with direct sparse CountSketch and FFT TensorSketch implementations using the same map. It sketches pair interactions without materializing the full outer product. The initial local benchmark found maximum coordinate differences near 3e-16 across its registered configurations; no end-to-end speedup follows.

Alternative operators under research include local sparse block binding, phase-oriented operations, event-based hashing and adaptive geometric transformations. Their suitability depends on support, precision, dimensionality, collision behavior and measured latency, rather than a universal complexity claim.

## What makes a meaningful geometry?

- Distinguishable role permutations and order, not merely unique IDs;
- Stable unrelated fields when one fact changes;
- Generalization to held combinations and contextual navigation;
- A real downstream effect at comparable physical dose;
- Explicit uncertainty/refusal when available evidence is insufficient.

Independent typed inputs in current experiments come from controlled source annotations. Autonomous semantic role parsing from arbitrary language remains an open problem.

**Sources:** [Blue A/B/C study](https://github.com/GitMaxer/lane1beta/blob/6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2/experiments/knowledge_core_unification/blue_zone_activation/REPORT_RU.md) · [NKB-1 implementation](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/ziwago/memory/native_knowledge_core.py) · [NKB-1 report](https://github.com/GitMaxer/lane1beta/blob/b22c96fe537a6635ec2b9d9e8571e33ce9abc07b/experiments/knowledge_core_unification/native_knowledge_consolidation/REPORT_RU.md) · [NKB-2 layouts and noise controls](https://github.com/GitMaxer/lane1beta/blob/aa05ed1a466d3bafdaa805b7366ef921a59d864a/experiments/knowledge_core_unification/nkb2_coordinate/REPORT_RU.md).

[Home](Home.md) · [Architecture](Architecture.md) · [Evidence atlas](Evidence-Atlas.md) · [Roadmap](Roadmap.md)
