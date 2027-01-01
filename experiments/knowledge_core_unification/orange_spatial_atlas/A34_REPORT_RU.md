# A34 · Learned directional factor geometry 24D/24D/16D

FIT-only unsupervised SVD per left context, right context, shared
unordered bridge (three local geometric fields). No POS labels for fit.
All same 64D point width; model metadata differs. Stability weights
from same word on two independent sentence halves vs shuffled word,
not labels. Three new seed9801..9803, held EWT/GUM/PUD as A33.
Mean macro nearest-category top1:
dense64 .4529; factor24/24/16 .5076; 32/16/16 .5043;
16/32/16 .4941; stability weights .5118 (approx .378/.325/.296).
All 9 panels baseline 24/24/16 beats dense; stability only marginal
advantage over equal mass, no claim learned semantic category.
Directional factor learning and shared context is a promising
readout-independent representation. Next unseen target-type adaptation.
