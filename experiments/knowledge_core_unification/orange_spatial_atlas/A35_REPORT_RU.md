# A35 · Unseen target-type context transfer and local learned chart

Withhold 1224 of 4898 target types before FIT (random, no category
labels), known3674. Fixed FIT-only marginals and latent basis for left/right/
shared factors 24/24/16. New target type context observations are from
first half of external EWT/GUM/PUD sentences. Held POS labels from disjoint
later half, evaluate nearest known reference type; no target label used
to fit chart or build new C. Unknown context columns ignored explicitly,
require >=2 observed contexts each directional factor and nonzero
geometry. These are withheld target rows, not necessarily words absent
from all source vocabulary/context columns.

3 new seeds9901..9903; 848/1634 possible type observations pass evidence
gate across nine repeated split panels. Factor macro mean .3519 vs
dense64 .3095; top1 mean .5790 vs .5487 (7/9 wins each metric). Local
correction fixture replaces left observed context by alternate even
sentences in same first half, right input identical; bit-exact right
factor preserved (counted 20352 held-type coordinates; full arrays
also verified). Bridge updates accordingly, no global normalization.
No category names acquired, no free speech. 1/1 test factor-local update.
