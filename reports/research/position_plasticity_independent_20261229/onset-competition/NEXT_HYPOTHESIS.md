# Next intervention hypothesis (not activated or qualified)

Native SLL score is linear in the final 516-dimensional decoder input. For two source-specific first-event reads a and b and two candidate columns g and q, the contrast D=(a-b)^T(W_g-W_q). For an SGD rank-one native projector write W'=W+eta*x*e^T, the exact-real arithmetic directional update is

    D'-D = eta * ((a-b)^T x) * (e_g-e_q).

Include column-wise optimizer preconditioning (effective error) and actual multiplicative decay if enabled, and validate FP32 rounded writes. This is a more selective target than the global cosine or protecting an input map.

Proposed prospective exposed-development design, no endpoint selected from held-out labels:

1. Record each real write's D before/after for role training forms only, using fixed training-only first-event read contrast a-b, and separate onset/continuation/EOS. Also monitor old literal onset and continuation teacher anchors from actual past training. Then repeat measurements with newly generated reads to distinguish fixed-reference protection and actual drift.
2. If a repeatable adverse write family is located, test a bounded one-sided correction of its actual native write direction: for a negative projected drift, remove only the component along d=a-b (subject to trust cap and actual current-target credit). Do not require freezing all W or the live encoder. Do not select token directly or inject answer information at inference.
3. Compare current stock protected credit, a matched no-direction/norm-only control, and contrast-aware protection. Distinguish correction of D from actual right argmax (D>0 alone does not guarantee either utterance is correct); insist on absolute full-vocabulary target margins, byte-exact sequence and learned EOS, eventless and negative-source controls, old knowledge, native write budgets and source owner unchanged.
4. Exposed 302/304 are mechanism development only. No threshold tuned on reserved fresh 305–308, including their unseen payloads, histories and UTF-8. Freeze all choices before extension. GPU test only after preregistered independent acquisition/control gates; current experiments cannot justify GPU.

## Relevant primary work

- [Neural competitive queuing of ordinal structure underlies skilled sequential action (Neuron, 2019)](https://www.sciencedirect.com/science/article/pii/S0896627319300455): sequence-position and action representations can coexist, motivating an explicit onset-vs-continuation analysis. Human motor planning, not Ziwago validation.
- [Stable task information from an unstable neural population (eLife, 2020)](https://elifesciences.org/articles/51121): stable task information can coexist with population drift; a fixed readout may still degrade. The relevant diagnostic is a task-dependent readout direction, not global representational proximity.
- [Manifold-constrained plasticity enables stable learning in recurrent neural circuits (PLOS Computational Biology)](https://doi.org/10.1371/journal.pcbi.1014719): supervised adaptation in a tracked intrinsic subspace is a useful candidate if readout and input representations move jointly. It is an abstract rate-reservoir model with explicit normalization, not native spiking or local physiological proof. Do not transplant it by default.
- [Statistics of cortical representational drift can enable robust readout (PLOS Computational Biology)](https://doi.org/10.1371/journal.pcbi.1014297): unsupervised compensation is limited by the ambiguity between real sensory changes and drift. Distinguishing source and history is important before adapting a readout.

All proposed changes remain prospective. The currently verified result is a crossed diagnostic at frozen readout, not a causal modification of closed-loop generation.
