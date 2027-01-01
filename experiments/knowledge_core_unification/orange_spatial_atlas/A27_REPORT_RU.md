# A27 · Exact partial materialization of relation superposition tree

For capacity16/64, block of 1/4/16/(64) leaf facts, rebuild canonical
binary subtree for affected group; retain only upper nodes. Source hash
tree still at fact granularity. Exact identical root/hash and full
rebuild with all cache sizes: 749568 coordinate comparisons,150 rebuild
checks over three new owners/corpora9101..9103, 48 updates per configuration.
Geometry cache bytes only (complex128, 512 real):
cap64 full524288, block4 131072, block16 32768, block64 8192.
CPU median per source update ~153us full, ~438us block4, ~1845us block16,
~5553us block64. Memory/latency tradeoff, not speedup by itself. Shared
dense source205852672 bytes not included in cache count; fact/hash metadata
also separate. A28 vectorized local block construction.
