# G23 – task-relative orientation rather than absolute distance regression

Scientific inspiration: Weinberger & Saul, *Distance Metric Learning for
Large Margin Nearest Neighbor Classification* (JMLR 2009),
https://www.jmlr.org/papers/v10/weinberger09a.html; Goldberger et al.,
*Neighbourhood Components Analysis* (NeurIPS 2004),
https://proceedings.neurips.cc/paper/2004/hash/42fe880812925e520249e808937738d2-Abstract.html.
This is a distinct, bounded relative-order method, not an implementation of
either algorithm. For each observed target preference, source differences d+
and d− yield positive context-weighted squared-distance margin
d−ᵀM_c d−−d+ᵀM_c d+. Normalize the training margin by common input norm sum
(to avoid large outlier pairs dominating), preserve geometric ordering.
Estimate a local orthogonal span from normalized signed rank contrasts,
jointly orient it across contexts, fit strictly positive local weights using
group-weighted logistic loss plus regularization. Orthogonal complement
remains isotropic. Source-version checked, no fact written, no authority.

Synthetic test verifies positive context metric, independent context groups,
foreign receipt refusal, low-rank directional discrimination, and read-only
arrays. Real WISDM experiment is exploratory after G21/G22 on the same public
corpus using new predeclared seeds, not external confirmation. 12 actor
disjoint direction panels (24/12/15), whole activity omitted FIT and CAL.
Target coarse paired device distances, 5% observed relative near-ties omitted
rather than inventing preference; all arms use identical 12D and triplets.
84,955 held triplets, repeated within actor, not independent samples.

**0/12** promotions at >2pp CAL gate versus strongest diagonal, raw
Euclidean, random, PCA or shuffled-frame control. Median group-weighted
held rank agreement .6530. Diagonal dominates 10/12 CAL panels. The
relative objective is meaningful, but additional learned orientation does
not justify extra complexity on these data. No production default,
no causal, HKB authority, native or semantic result. Avoid more repeated
reweighting of this same corpus without independent evidence.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_relative_orientation --wisdm /path/to/wisdm-dataset.zip
