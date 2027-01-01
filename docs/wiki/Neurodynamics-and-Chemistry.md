# Neurodynamics and chemistry

> **Research snapshot:** 1 January 2027 · Lane 1 Beta / SDO Lab. Experimental status is tied to the cited revision, not the moving branch head.

## Cortical and dendritic structure

The routed columns receive continuous afferent currents, integrate feed-forward, feedback and recurrent information and emit physical spiking events. Routing selects an active subset of cortical experts; it is not itself a language decoder.

One native dendritic tree uses seven branch masks partitioning the **same 64 afferent coordinates**. The weight tensor has logical shape `[7,64]` but ownership is disjoint; this is not 448 independent native afferents. Branch-to-soma coefficients have shape `[N,7]`. Local dynamics include branch activation and plateau evidence, somatic and apical error paths, and conditional plasticity.

The existing [DendriticTree.learn](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/ziwago/core/dendrite.py#L457-L618) updates basal branch weights and branch-to-soma coefficients from actual participation and error. The apical gate is updated only when an appropriate apical error is supplied. Therefore, a frozen gate does not imply that all dendrites were frozen.

## Chemical coupling

Chemistry is part of the modeled state. ATP and adenosine participate in metabolic availability, while neuromodulatory signals influence gates and local update strength. The exact action depends on the configured native path. These variables are simulated, and time/energy figures in reports are not automatically calibrated to biological concentration, joules or physical neuromorphic hardware.

A historical opt-in experiment connects previous H2S occupancy to effective D-serine and the native zonal NMDA gain. It keeps global D-serine unchanged and preserves causal tick ordering. [Baseline architecture](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/docs/ARCHITECTURE.md) documents the boundary.

## Event pathway

NeuroMesh integrates routed activity and recurrent events. A source tag specifies actual provenance; identical spike **counts** may hide different identities, timing or order. Conversely, different analog branch potentials or membrane margins can produce exactly the same spike stream.

This distinction is central to the current work: the model must learn to emit **informative events**, not merely more events.

## Engineering directions

- Use local chemistry-conditioned plasticity, not arbitrary gain increases.
- Compare specialized branch representations and unified readout under the same exposure and cost.
- Pin non-target receivers when evaluating a local learning rule.
- Distinguish event counts, model energy proxies, measured latency and hardware energy.

**Sources:** [native architecture](https://github.com/GitMaxer/lane1beta/blob/e21f0cb24a883749340c5f1c8e00e31f7bf3786c/docs/ARCHITECTURE.md) · [AGN-1](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/adaptive_geometric_neurodynamics/REPORT_RU.md) · [Blue conserved conductance](https://github.com/GitMaxer/lane1beta/blob/77617753dcd4e12039daa8ad539efbce7f9a432d/experiments/knowledge_core_unification/blue_conserved_synaptic_readout/REPORT_RU.md).

[Home](Home.md) · [Architecture](Architecture.md) · [Evidence atlas](Evidence-Atlas.md) · [Roadmap](Roadmap.md)
