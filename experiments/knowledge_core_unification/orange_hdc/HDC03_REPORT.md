# HDC03 — source-verified peeling extends effective superposition load

52 new independent synthetic panels. Current exact source+revision commitment verifies pointer candidate before any cancellation; remove only known-correct bound contribution from temporary local residual. No mutation of owner counters or authority, no unverified guess used as cancellation. Eight rounds fixed. Direct cleanup, HDC01 untrusted joint coordinate, verified peeling and exhaustive exact commitment scan (same pointer codebook) compared.

|D|M|Direct verified|Joint verified|Verified peeling|Total|
|--:|--:|--:|--:|--:|--:|
|512|64|153|217|256|256|
|512|128|156|98|512|512|
|512|256|127|67|296|1024|
|512|512|145|89|246|2048|
|1024|64|235|256|256|256|
|1024|128|296|395|512|512|
|1024|256|319|184|1024|1024|
|1024|512|285|145|681|2048|
|2048|64|256|256|256|256|
|2048|128|472|512|512|512|
|2048|256|608|1024|1024|1024|
|2048|512|627|360|2048|2048|
|1024|256 + integer noise|316|180|1024|1024|

At D/M=4, all 12 noiseless panels of this fixed inventory fully recovered; untrusted joint solver often failed. Noise ±2 at D/M=4 also all four recovered. Severe load D/M≤2 fails; exact scan always recovers all pointers by checking all possible 128 commitments, so use deterministic fallback when exact authority/latency permits, not geometry hallucination. Zero wrong verified, exact reconstruction of residual from original bundle and verified contributions; local copy only, epoch/directory/counters unchanged. 16 local tests passed. This is stronger capacity **with external verification**, not universal decoding capacity or success without source evidence.

CPU median D1024/M256: .129s peeling vs .337s exhaustive hash scan (~2.61×); D2048/M512 .276s vs .558s (~2.02×), both fully recovered. Exact known-key table still much faster if pointer is stored directly; no general claim over dictionary. Geometry helps accelerate source-commitment resolution/partial memory, not create new facts. At overloaded dimensions, incomplete peeling may be faster because it returns incomplete result; not a fair full recovery speed claim. Candidate verified on exact synthetic commitment, not physical owner authentication or native speech.

Next use native-compatible sparse block modular binding to reduce codebook/counter memory and local query arithmetic, same source revision contract. More research: [Sparse block binding](https://arxiv.org/abs/2009.06734), [Efficient HDC with spiking phasors](https://pubmed.ncbi.nlm.nih.gov/39106467/), [SpikeHD](https://www.nature.com/articles/s41598-022-11073-3), [Distributed representations in neuromorphic recurrent state machines](https://iopscience.iop.org/article/10.1088/2634-4386/ada851), [Fractional power encoding](https://arxiv.org/abs/2109.03429), [DistHD adaptive encoding](https://arxiv.org/abs/2304.05503), [OnlineHD](https://ieeexplore.ieee.org/abstract/document/9474107). Most cited classifier/hardware results differ from Lane's source-bound episodic lexical problem, no direct extrapolation.
