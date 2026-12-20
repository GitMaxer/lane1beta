# Ziwago18

Ziwago18 is a research project exploring a digital organism built from local spiking cortical circuits, a recurrent synaptic mesh, event memory, physiology and a learned language decoder.

## Current status

The repository contains an experimental architecture and several controlled language demonstrations. The system can produce some short, structured multiword answers. Free generation on held-out natural language has not been established. A recent small natural-data probe reached 1 correct next-token choice across 27 held-out content positions and 0 exact answers across four free replies. These measurements are too small to estimate broad language ability.

The current research focuses on preserving participant identity across a reply, matching learning and generation to physical neural events, and measuring where GPU execution helps. The new scene-continuity path remains an opt-in experimental profile.

## Start here

- [Project concept and research goals](ZIWAGO_PROJECT_CARD.md)
- [Technical learning architecture and roadmap](docs/ZIWAGO_SCALABLE_LEARNING.md)
- [Latest participant-continuity and scaling evidence](reports/speech/scalable_continuity/DECISION.md)
- [Module status map](MODULE_MAP_2026-11-13.md)
- [Module status table](MODULE_MAP_TABLE_2026-11-13.md)
- [Agent and machine-work rules](AGENTS.md)

## Architecture at a glance

```mermaid
flowchart LR
  I[Input and context] --> E[Local cortical columns]
  E --> M[Recurrent synaptic mesh]
  M --> S[SpikingLanguageLoop]
  S --> D[Single full-vocabulary BPE decoder]
  D --> O[Token]
  O --> I
  E --> H[Fast event trace]
  H --> S
  C[Physiology and modulators] --> E
  C --> M
  C --> S
  L[Local learning and sleep] --> M
  L --> D
```

This diagram summarizes the intended connected path. Individual paths vary by profile. Consult the technical roadmap and evidence report for measured wiring and limitations.

## Research discipline

Ziwago is not presented as a generally capable language model. Claims about transfer, retention, natural generation, throughput and biological plausibility need held-out measurements and controls. Experimental profiles should record their data, configuration, trained token support, timing and full response strings.
