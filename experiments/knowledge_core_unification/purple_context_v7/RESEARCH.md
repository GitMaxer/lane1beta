# Geometric motivation (not evidence of Ziwago functionality)
- Mu and Viswanath, ICLR 2018, [All-but-the-Top](https://arxiv.org/abs/1702.01417).
  Removing common mean plus high-variance directions improved numerous
  off-the-shelf word-representation benchmarks. Here only remove the
  mean of the independently observed *context block*, renormalize it,
  and preserve cue anchor/op/actual query coordinates; we neither
  implement their PCA pipeline nor infer their NLP metrics on Ziwago.
- Li et al., EMNLP 2020, [On the Sentence Embeddings from Pre-trained
  Language Models](https://aclanthology.org/2020.emnlp-main.733/).
  Unsupervised normalizing flows address anisotropy in BERT embeddings.
  Our 24D local source-only mean subtraction is far simpler and does
  not use BERT, pretrained sentence targets or normalizing flows.
- Mante et al., Nature 2013, [Context-dependent computation by recurrent
  dynamics in prefrontal cortex](https://www.nature.com/articles/nature12742).
  Their observed and modeled neural population trajectories motivate
  inspecting context-axis distinctions through actual temporal dynamics,
  not assuming that an input angle is equivalent to a native decision.
- Rigotti et al., Nature 2013, [The importance of mixed selectivity in
  complex cognitive tasks](https://www.nature.com/articles/nature12160).
  Distributed task-relevant mixed selectivity motivates testing
  role×context binding rather than eliminating all shared structure.
For two normalized distinct context vectors u1,u2, subtracting their
mean yields ±(u1-u2)/2, exactly opposite directions before rounding.
A favorable binary result therefore does not prove scalability; P09
prospectively tests three contexts with independent labels and code
norm unchanged. A globally recomputed mean may shift existing addresses
when adding a context: anchor/version policy must be validated before
online use. An angle-matched sham is essential to separate contextual
contrast from mere perturbation amplitude.
