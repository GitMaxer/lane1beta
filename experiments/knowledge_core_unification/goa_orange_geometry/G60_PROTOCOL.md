# G60 — few-shot context-local relation operators on explicit lexical pairs

Scientific motivation: TransE (Bordes et al., NeurIPS 2013,
https://proceedings.neurips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html)
models a relation as translation; RotatE (Sun et al., ICLR 2019,
https://arxiv.org/abs/1902.10197) uses complex rotations. G60 is not
these trained global entity-embedding models: freeze actual source-only
lexical features at 64D, and learn a temporary relation operator from a
small EXPLICIT set of observed pairs in the present lexical context.
No graph expansion, no link completion/factual claim. Absent pointers
are merely distractors for retrieval of an observed source pointer.

Pinned WordNet3 noun source from GEO10, observed direct hypernym and
part-meronym pointers, same 11 feasible lexicographer categories. New
seeds 23141/23143/23147 split 5 FIT /3 CAL /3 HELD disjoint categories
per relation. For each category, choose nested 8/16/32 local explicit
pairs with disjoint entities (seeded order, no target ranking tuning);
exclude ALL largest support entities from test query and candidate
inventory, same 32-candidate sets across budgets and models. Cap64
distinct source queries/context; observed gold pointer, 15 hard lexical
non-gold, 16 seeded random, exclude other observed gold pointers.
Underlying 128D deterministic text hash from GEO10, fixed random
orthonormal64 projection shared across all arms; raw128 audit.

Controls: raw64, raw128, local target centroid, FIT global translation,
local translation, source-sim weighted translations fixed temperature
.2/.5, dual ridge delta .1/1, global full affine trained FIT only
(larger source/memory audit). Geometric arms: local complex unitary
phase (32 angles), local complex diagonal ridge (64 real coefficients),
local orthogonal and affine ridge in same support-defined rank4/8
subspace with explicit identity outside, same 64D and same support;
translation vs complex ridge equal 64 real coefficients. Record total
retained numerical bytes and acquired support pairs, global train count
separate. No HKB write or new authority, no native 64D decoder claim.

For each seed/relation/budget choose strongest simple control and geometry
arm on CAL category-mean MRR; promote only geometry >.02 absolute MRR
AND each of 3 independent CAL categories improves vs same control.
Freeze per split before HELD. Report all arm held MRR/top1, actual source
support/eval inventory digests, match count, memory and CPU, no tuning
on held. Repeated categories across seeds are not new independent
corpus. Synthetic exact unitary and rank-subspace operator sanity tests.
