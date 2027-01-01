# AGN · Adaptive geometric neurodynamics

> **Research snapshot:** 1 January 2027 · Lane 1 Beta / SDO Lab. Experimental status is tied to the cited revision, not the moving branch head.

**Status:** opt-in research in `multidimensional`; native source tree unchanged at AGN-1 publication. Physical CI was queued at the time of this snapshot. No language or native superiority claim.

## Why this mechanism exists

A 64D structured representation can distinguish meaningful relations yet produce an identical spiking response. AGN investigates initial geometry-to-spike encoding: how typed geometry reaches actual dendritic contacts and how a local neuron can learn to discriminate it.

## Seven logical lanes, 64 physical contacts

The encoder emits object, relation, context, OR, OC, RC and ORC lanes. Each logical lane is 64D; the existing physical dendritic tree has only 64 total disjoint contacts. AGN uses balanced signed local bins to map each lane to its assigned physical indices. The chart has orthonormal rows (P Pᵀ = I) and is norm-nonincreasing. The transpose reconstructs the retained row-space component; a 64-to-approximately-9 projection is necessarily lossy.

A separate sparse event codec proposes graded currents and supports energy- and budget-dependent contact selection. A numerical event is not a biological spike. A 64-event packet may need hundreds of rate-equivalent unit pulses; hardware communication benefit needs independent measurement.

## Local adaptation

AGN's independent correction conductance layer learns from actual delivery, exposure-time native basal weight, branch/plateau evidence, somatic prediction residual and chemistry. It caps updates to at most four contacts per event and uses up to 64 scalar conductances per tree (256 parameter bytes, excluding metadata). This is an experimental associative rule, not a replacement of native synaptic weights and not a proven task gradient.

## Evidence

In the report's controlled synthetic sparse input/budget-24 panel:

| Operator | Global correct /8064 | Counted operations per frame |
|---|---:|---:|
| Gather | 4055 | 128 |
| Flat pooled | 5499 | 782 |
| Dense orthogonal | 6478 | 4160 |
| Balanced local chart | 6873 | 120 |

The count is a proxy, not measured energy or whole-model latency. With dense inputs the balanced global score is 6424 vs gather 6407, a much smaller difference. A strong support-preserving flat comparison exactly matches the compact fixed typed reconstruction metrics in another panel. The compact support, rather than semantic labels alone, explains a substantial part of its advantage.

The physical pilot uses two tiny actual Flat seeds, known sensory role labels, matched stock/flat/typed/adaptive arms, ordinary ticks and no SLL or language invocation. It does not yet test autonomous interpretation or preservation of language skills. The critical next result is a reproducible held difference in ordered spike identity/timing at controlled delivery, not merely a different analog state.

**Sources:** [AGN-1 report](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/adaptive_geometric_neurodynamics/REPORT_RU.md) · [contact operator](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/adaptive_geometric_neurodynamics/contact_transport.py) · [physical CI](https://github.com/GitMaxer/lane1beta/actions/runs/53197430157).

[Home](Home.md) · [Architecture](Architecture.md) · [Evidence atlas](Evidence-Atlas.md) · [Roadmap](Roadmap.md)
