# Blue03D — compositional facet and trajectory geometry (detached)
## Why
A stable identity/role address is valuable, but scope alone cannot protect physical distinguishability. Splitting the existing 24D role block into many tiny blocks may destroy the underlying identity geometry. A binding operation can instead express a relation as an orthogonal operator in the same representational space. The native recurrent/physical effect remains a separate test.

### Exact encoder capacity
Actual source class CompositionalVSABPEEncoder (native runtime digest 87de8c34…, exact GPT-2 assets; same 2048→64 numerical configuration as Flat), 1024 fixed hash-selected uppercase-leading public BPE literals, three seeds (3013,3041,3067); native 24D source projection. Literal tokens are not a semantic/name inventory. Reported counts are detached angular geometry, not physical spike/CA3 observations.

| Method | Same-literal inter-facet separation | Native .985 near-ambiguous codes, per seed (out of 8192) | Preserves within-facet Gram geometry? |
|---|---|---:|---|
| Scope only, 8 | identical vectors (cos≈1) | 8192 each | exact |
| Split 8×3D | orthogonal | 8171–8183 | no; max difference 1.77 |
| Random independent 8 rotations | same-literal max cos .7067–.7258 | 0 each | yes; error <5e-7 |
| Octonion-derived 8 orthogonal operators | same-literal max absolute cos <6e-8 | 0 each | yes; error <4e-7 |
| Signed 16 operators (16384 codes) | same-literal max positive cos <6e-8; antipodal for sign pairs | 0 each | yes; error <4e-7 |

All octonion8, random8 and signed16 codes have **zero** possible near-ambiguity even under conservative two-sided .0625-rad bounded contextual perturbation: bare positive cos risk threshold .955801535978. Octonion8 maximum different-literal cross-facet cosine .88302 (worst seed), below that bound. The signed16 extension has antipodal pairs; a positive-cos geometric result is not proof of biological sign discrimination. Random orthogonal also passes; exact same-literal orthogonality is an additional algebraic property, not evidence that octonion binding is behaviorally superior. Source-key authority already prevents cross-key row merges; detached geometry measures potential ambiguity before that backstop. This sample is much smaller than the full BPE vocabulary and doesn't test multi-token names.

The construction uses left multiplication by the eight Cayley–Dickson basis units, implemented as real 8×8 signed permutation matrices and repeated three times within 24D. Each preserves norm and each distinct pair has skew-symmetric relative transform, guaranteeing zero inner product between their images of the same real vector; actual float tolerance checked. No target-trained parameters. Repeated independently on all three seeds. Raw source vectors, projected vectors, operators and exact source inventory are published.

### Trajectory composition
A good single-relation address is **not automatically an unambiguous path encoding**. Exhaustively enumerate 84 ordered relation paths (four operators, length 1–3, repeats included). At 1024 actual literal vectors each seed, 3,569,664 same-source comparisons per mode per seed:
- Static operator multiplication: 138 equal operator pairs, 154 antipodal operator pairs, **141,312** positive near-aliases per seed. Reversal of two anticommuting relations can merely flip sign; repeated/cyclic and permuted paths can collapse.
- Position-tagged orthogonal composition (fixed independent positional transforms, no fitting): 0 equal/antipodal operator pairs, **0** near-aliases and **0** conservative possible near-aliases per seed. Maximum same-source cross-path cosine .82938 over all seeds. Within-path source Gram preserved; all 840 common-prefix pairs have exactly equal intermediate transforms across both modes.

The positional seam retains a prefix trajectory while distinguishing ordered endpoints in the tested length range. It does not show semantic paraphrase recognition (typed path sequence is supplied), cross-literal global path capacity, native physiological viability, productive rule inference or full graph traversal. Preserve observed path identity and authority and test actual Mesh/readout before treating this as a runtime law.

### Scientific context (not implementation evidence)
- Kleyko et al., [Vector Symbolic Architectures as a Computing Framework for Emerging Hardware](https://arxiv.org/abs/2106.05268): motivates compositional distributed binding and superposition.
- Zeng et al., [Continual Learning of Context-dependent Processing in Neural Networks](https://arxiv.org/abs/1810.01256): context-dependent mappings and orthogonal protection motivate distinguishing relation geometry from learning interference.
- Flesch et al., [Modelling continual learning in humans with Hebbian context gating and exponentially decaying task signals](https://arxiv.org/abs/2203.11560): model of context-conditioned gating and separable representations. None directly validate the Lane1 organism.

## Reproduce
With the exact stock native source and dependencies used by Blue02, add experiment helper directories to PYTHONPATH as in its launch.sh. Execute:
    python capacity.py --repo /exact/native/checkout --assets /assets/root --out /fresh/out
    python path_geometry.py --input /fresh/out --out /fresh/path
    sha256sum -c SHA256SUMS

CPU capacity process 7.88 s, guard peak 357.6 MiB, exit 0. No native train/eval ticks are claimed for either detached study.
