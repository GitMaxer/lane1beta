# A39 · Paired context stability metric: negative generalization

FIT independent EWT sentence halves, lexical identity supplies pair
association but no POS/class labels. Known types only; metric FIT/CAL
disjoint types. Within-type difference covariance, midpoint covariance,
regularized whitening or relative generalized metric; fixed local
24/24/16 vs dense64. CAL selects ridge and mode or raw. Local map
preserves other factors and refuses absent field (zero remains zero).

3 new chart seeds10201..3, 1064 held target-type observations with both
external context halves. CAL same-type retrieval improves in all3
owners; HELD mean same-type top1 raw .2316, local .2262, dense .2111.
Mean paired cosine .6782/.3268/.3033 (different metrics). No reliable
transfer advantage. Do not select whitening by default. Need separate
context-dependent modes rather than treating variation solely as noise.
1/1 local metric test.
