# HDC57 — shift-equivariant sequence retrieval: no advantage over exact source edit

Completed four seeds, 512/2048 sources and 128 queries per modification per size. Exact edit and each multiresolution complex sketch yield 128/128 origin-rank-one for exact, swap, substitute, indel and global shift at both sizes. Absolute-position single-channel sketch loses ten indel cases per size (118/128), while the orderless bag returns only 72/128 or 62/128. Unrelated probes are not abstention measurements: some methods return an arbitrary nearest source.

At N=2048 median all-query latency is 5.93 ms exact edit vs 14.89–15.23 ms sketches. Each sketch uses 16 MiB vs 64 KiB raw sequence representation (256×). The task is too easy; no accuracy, storage or latency argument for integration. HDC59 increases near-neighbor interference and tests explicit independently qualified fields. No native learning, no physiological evidence.
