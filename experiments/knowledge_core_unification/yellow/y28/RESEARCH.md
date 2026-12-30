# Evidence and modeling boundaries

The modification is a numerical engineering hypothesis for the current
compressed-time physiology, not an estimate of actual neuronal ATP
recovery constants.

- Dworak et al., *Sleep and Brain Energy Levels: ATP Changes during Sleep*
  (2010), https://pmc.ncbi.nlm.nih.gov/articles/PMC2917728/
  measured a rise in ATP in wake-active regions during spontaneous rat
  sleep; sleep deprivation abolished it. Supports explicit ATP recovery,
  not a particular Ziwago recovery multiplier.
- *Intracellular ATP levels in mouse cortical excitatory neurons varies
  with sleep–wake states* (2020),
  https://www.nature.com/articles/s42003-020-01215-6
  used in-vivo ATP measurements; neuronal activity and metabolism have
  state-specific dynamics, reinforcing that a single scalar is simplified.
- *Adenosine signalling to astrocytes coordinates brain metabolism and
  function* (Nature 2024), https://www.nature.com/articles/s41586-024-07611-w
  demonstrates a glial metabolic feedback pathway linked to sleep and
  memory in mice. Suggests later local demand-sensitive supply, but the
  present intervention changes one explicit scalar to isolate mechanism.
- Bjorness et al., *An Adenosine-Mediated Glial-Neuronal Circuit for
  Homeostatic Sleep* (2016), https://pmc.ncbi.nlm.nih.gov/articles/PMC4812131/
  shows glial adenosine kinase and neuronal A1 receptor roles in
  sleep-homeostatic expression; not a justification to force adenosine.
- *Extracellular adenosine in the human brain during sleep and sleep
  deprivation: an in vivo microdialysis study* (2006),
  https://pubmed.ncbi.nlm.nih.gov/16676778/ reports no rise in sampled
  non-basal-forebrain sites after sleep deprivation. Important limitation:
  global mean-zone ADO is an engineering choice, not established universal
  biological gate.
- Girardeau et al., *Selective suppression of hippocampal ripples impairs
  spatial memory* (2009), https://www.nature.com/articles/nn.2384
  separated suppression of ripples from global sleep architecture. This
  motivates a matched recovery observer vs guarded actual language write
  rather than equating physiological sleep with successful acquisition.
- *The effects of targeted reactivation on memories cued once or multiple
  times during a nap* (2025), https://doi.org/10.1016/j.neuropsychologia.2025.109275
  studies event count and memory outcomes; replay count alone does not
  demonstrate improved storage or native language expression.

## Design

For measured last 1024 NREM effective-load mean $L_z$, use the existing
native energy equation $E'_z=r(1-E_z)-bL_zE_z$.
At constant $L_z$, (E_{infty,z}=r/(r+bL_z)).
Choose (r=bL_{max}E_*/(1-E_*)), with $E_*=.85$, above the unchanged
wake ATP threshold .8. The calibrated multiplier is
$m=r\tau_{ATP}$ where (	au_{ATP}=6000) model ms.

This approximates a time-varying actual load with its recent mean; the
native system's endogenous activity, calcium loads, ATP/ADO coupling,
VLPO/OX and other gates determine actual success. Compare all arms at
equal physical ticks without direct state changes or requested sleep.
Once actual wake/replay confirmed, a future local closed-loop recovery
policy could use measured ATP/load with bounded supply capacity and
control effort, but only if matched evidence warrants it. Changing
several physiological mechanisms at once would prevent attribution.
