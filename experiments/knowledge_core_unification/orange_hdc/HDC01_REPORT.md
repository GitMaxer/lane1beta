# HDC01 — residual cleanup improves capacity only below an overload regime

208 fixed synthetic panels (4 seeds, 3 dimensions, 4 loads, typed/independent keys, iid/correlated payloads, plus noise) and 25,088 source-pointer associations. Direct MAP unbind + full pointer-codebook nearest correlation versus monotone sequential residual coordinate cleanup, max six sweeps. No known pointer assignments used by decoding; strict integer residual energy and full reconstruction checked every sweep. Results HDC01_RESULTS.json. Five unit tests passed.

|D|M associations per bundle|Direct|Joint|Total|
|--:|--:|--:|--:|--:|
|512|32|459|512|512|
|512|64|594|847|1024|
|512|128|605|355|2048|
|512|256|540|281|4096|
|1024|32|511|512|512|
|1024|64|945|1024|1024|
|1024|128|1202|1821|2048|
|1024|256|1183|670|4096|
|2048|32|512|512|512|
|2048|64|1018|1024|1024|
|2048|128|1844|2048|2048|
|2048|256|2402|3893|4096|

Noiseless rows above; overall including noise direct13,018/25,088, joint15,285/25,088. 112 improved panels, 55 degraded, remainder identical. At D/M=4 and 2 systematic degradation despite monotonically decreasing objective. D/M=8 improves many but not all; D/M≥16 exactly decoded all noiseless tested panels after cleanup. This is a fixed synthetic observed envelope, NOT a universal HDC capacity guarantee. Objective minimization does not guarantee true finite-symbol assignment; aggressive cancellation propagates wrong keys. Typed composite keys and repeated payloads included to avoid only IID ideal. No evidence yet on native Lane responses.

## Mathematics and next design
B=Σ k⊙v. Holding others fixed, r_j=B−Σ_{i≠j}k_i⊙v_guess_i. Candidate v minimizes squared residual by maximizing r_j·(k_j⊙v) because all bipolar words have equal D. Strict score improvement yields exact energy drop 2Δscore, no equal-energy cycle. Independent exact integer sums bound FP32 correlation operations to below 2^23 absolute magnitude. It is an iterative approximate discrete solver, not a proof of globally correct assignments.

Next: fixed load admission / sharded bundles at equal total counter budget with **new independent seeds**, never allow overload silently. Separate exact current source/version verification from approximate ranking. Reversible integer writes, replacement/revocation and conflict handling; memory/latency include authority metadata. Exact direct dictionary remains baseline and may be preferable for exact known key; HDC candidate geometry only where useful. Do not feed candidate answer to speech.

## Primary sources and limitations
[Kleyko et al., HDC/VSA Survey I](https://arxiv.org/abs/2111.06077) and [II](https://arxiv.org/abs/2112.15424): operations, variants and applications; [Frady et al., sequence indexing and working memory](https://arxiv.org/abs/1803.00412): crosstalk/capacity in recurrent random codes; [Kleyko et al., Efficient Decoding of Compositional Structure](https://pubmed.ncbi.nlm.nih.gov/37187162/): interference cancellation and improved empirical information-rate bounds under studied conditions; [Frady et al., resonator networks](https://arxiv.org/abs/2007.03748): factorizing products when factors unknown (distinct from known-key bundle cleanup). Our algorithm is a transparent coordinate residual reference, not a replication of all paper variants. [Sparse block variable binding](https://arxiv.org/abs/2009.06734) and [HDC/VSA emerging hardware](https://pmc.ncbi.nlm.nih.gov/articles/PMC10588678/) motivate sparse and fixed precision routes, not energy claims on Lane.
