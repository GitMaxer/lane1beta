# Blue03E — observed relation/facet compiler
**Detached candidate interface, not a native authority or neural parser.** Extends the exact shared input_compiler/compiler.py (SHA 2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5) with an independently annotated facet label on query charts, requiring a unique label and ≥2 independent source groups. This addresses the rigidity of the hand-authored fixed query classifier used by native Blue03B/C. A candidate is not allowed to self-register; the compiled byte/role/facet receipt still needs independently current source witnessing.
 
96 observed sources across 24 groups; multilingual exact byte spans, two roles and two facets, 3 fact and 3 query families. Balanced new pairings; the observed fact/query combinations are only diagonal, and held-out recombinations use independently qualified chart parts. Results:

| Panel | Whole fact/query chart | Factorized typed chart |
|---|---:|---:|
| Known chart | 96/96 | 96/96 |
| New fact×query recombinations | 0/192 (abstained) | 192/192 |
| Unseen fact family | 96/96 abstained | 96/96 abstained |
| Additional unsupported | — | 20/20 abstained |

All 288 supported compiled candidates produce exact public GPT-2 BPE source receipts, 504 of 576 literal spans span multiple BPE tokens. Conflicting facet annotation, duplicate source group, modified claimed facet and reversed/truncated actual input BPE all refused. No answer inventory or teacher labels used. All receipts explicitly authority=false/execution_permitted=false.

The model learns a supported observed query signature from source observations, not the answer. It handles recombination of previously witnessed query and fact charts while refusing wholly unseen syntax, rather than inventing semantics. A next integration step is independent authorization of these compiled facet candidates and a native replay on new multilingual source occurrences. No native train/eval ticks claimed; no arbitrary syntax or open vocabulary knowledge claim.

Reproduce: python test_facets.py --repo /exact/native/checkout --assets /assets/root --out /fresh/raw.json . Exact base compiler and BPE pins enforced; compressed raw and counters included.
