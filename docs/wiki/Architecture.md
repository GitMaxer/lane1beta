# Architecture · The native recurrent organism

> **Research snapshot:** 1 January 2027 · Lane 1 Beta / SDO Lab. Experimental status is tied to the cited revision, not the moving branch head.

## Native pathway

```mermaid
flowchart TD
  A[Input and token history] --> B[Sensory VSA and query preparation]
  B --> C[Thalamic gating and cortical routing]
  C --> D[Cortical columns: synapses and dendritic dynamics]
  D --> E[NeuroMesh: event integration and recurrence]
  E --> F[Coincidence SLL: native features and token scores]
  F --> G[Selected token and next state]
  G --> B
  H[Context and hippocampal memory] --> B
  I[Chemistry and local metabolism] --> C
  I --> D
  D --> I
```

This diagram describes functional dependencies, not an assertion that all modules execute exactly once in a linear sequence. The biological clock, physical state and feedback determine subsequent ticks.

| Component | Purpose | Source |
|---|---|---|
| Flat owner | Coordinates dialogue, state, generation and learning | [flat.py](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/ziwago/organism/flat.py) |
| Integrated physiology | Owns the coupled physical tick | [integrated.py](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/ziwago/organism/integrated.py) |
| Cortex | Routed cortical columns, local synapses, feed-forward, feedback and recurrent dynamics | [cortex tree](https://github.com/GitMaxer/lane1beta/tree/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/ziwago/cortex) |
| Hippocampal and contextual paths | Memory and query conditioning | [memory tree](https://github.com/GitMaxer/lane1beta/tree/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/ziwago/memory) |
| Coincidence SLL | Accumulates native features and computes vocabulary scores | [spiking_language.py](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/ziwago/cortex/spiking_language.py) |

A generated token feeds back into the context. A native tick is not synonymous with a token, a trainer iteration or a tensor operation. At the language boundary, a correct answer requires both the intended tokens and the organism's own EOS.

## Research evolution

The baseline sensory embedding and native readout were originally designed around a shared compact vector. New research separates these concerns:

1. **C:** typed, compositional geometric representation of content.
2. **B or ZAP:** independent zone activation and metabolic budget.
3. **HKB:** persistent geometry and source-qualified memory.
4. **GOA:** learned orientation and navigational proposals over that geometry.
5. **Native readout:** role-qualified geometry to basal afferents, dendritic events, MESH and SLL.

NKB-1 introduced an opt-in post-CA3 connection to the real native cortical path; later versions added role addressing and a shared geometry interface. The AGN-1 and Blue mechanisms remain experimental, not substitutes for all baseline components.

The goal is not merely to distribute trainable weights across a larger tensor. It is to preserve useful relationships and make them causally available to the organism while its state and behavior evolve.

**Primary sources:** [baseline architecture](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/docs/ARCHITECTURE.md) · [NKB-1](https://github.com/GitMaxer/lane1beta/blob/b22c96fe537a6635ec2b9d9e8571e33ce9abc07b/experiments/knowledge_core_unification/native_knowledge_consolidation/REPORT_RU.md) · [NKB-3](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/nkb3_unified/REPORT_RU.md) · [AGN-1](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/adaptive_geometric_neurodynamics/REPORT_RU.md).

[Home](Home.md) · [Architecture](Architecture.md) · [Evidence atlas](Evidence-Atlas.md) · [Roadmap](Roadmap.md)
