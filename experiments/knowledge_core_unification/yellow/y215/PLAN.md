# Y215 certified compact all-rival affine envelopes for repeated direction probes
New continuation: reduce numerical guard witness work without dropping
any potential rival. For actual current fixed W, source probe Q, rank-one
error e and gain g, variable z appears per source only through
t_i = Q_i·z, bounded by original teacher L2 radius. Each target-minus-
rival score is affine in t_i. Use one conservative Y212 FP32 score
error envelope for the maximal permitted radius, not smaller candidate-
specific norms. For lower/upper numeric envelopes, remove a rival line
ONLY if a known anchor line is strictly below it at both interval
endpoints, with FP64 safety buffer. Dominance then holds throughout
the interval. Keep ties and undecidable lines; validate exact interval
domain, all-rival lower/upper proof with independent full scans of actual
source and chosen direction evaluations, and actual FP32 W clone.
Compare isolated preparation + repeated query cost, retained counts,
tolerance and candidate proof relative to Y214. No authority from
numerics, no live model, no altered already-running Y195. If the
conservative maximum-radius bound excludes candidates, report rather
than relax. Candidate optimization only if verified.
