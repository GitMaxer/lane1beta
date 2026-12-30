# Scientific context: first-spike timing is not a single gain knob

- [Rodriguez-Molina, Aertsen & Heck (2007), PLoS ONE e319](https://pmc.ncbi.nlm.nih.gov/articles/PMC1828624/).
  Whole-cell experiments in layer V pyramidal neurons separately varied simulated synaptic current rise/decay, amplitude, synchrony and noise. Near threshold, decay kinetics could dominate spike-time precision; faster rise alone is not a general cure. The result motivates the deliberately bounded rise-only P42 ablation and a later independent decay/temporal-dispersion comparison, not direct mapping of biological times to Ziwago.
- [Mensi, Hagens, Gerstner & Pozzorini (2016), PLoS Computational Biology e1004761](https://pmc.ncbi.nlm.nih.gov/articles/PMC4764342/).
  In vitro fluctuating-current experiments and an inactivating generalized integrate-and-fire model show threshold dynamics coupled to subthreshold voltage and input statistics. They motivate separating actual voltage-to-threshold gap, conductance-dependent integration and threshold adaptation in P41 instead of applying an unconditional threshold reduction. The article provides public model/data code via the authors' [GIFFittingToolbox](https://github.com/pozzorin/GIFFittingToolbox); compatibility or a performance advantage in Lane has not been established.
- [Nonlinear Interaction between Shunting and Adaptation Controls a Switch between Integration and Coincidence Detection in Pyramidal Neurons](https://pmc.ncbi.nlm.nih.gov/articles/PMC2913017/).
  The indexed primary abstract describes dynamic-clamp experiments where shunting and adaptation together changed firing mode. This is supplementary motivation to measure inhibition and adaptive thresholds jointly; the full article could not be opened in this research pass.

## Native integration diagnostic

At the actual comparator, the code computes
`V_next = V_inf + (V_entry - V_inf) q_s`,
`q_s = exp(-dt * g_total / C_m)`, then compares against its
actual effective threshold. For frozen within-step conductances
and threshold, a cell with V_entry <= threshold < V_inf may
cross after a finite integration delay; if V_inf <= threshold
and V_entry <= threshold, extending that *fixed* step cannot
produce a crossing. Native inputs, threshold, recurrent state
and noise actually evolve each tick, so this is a local bound,
not a forecast of the real organism's crossing time. P41 uses
the exact evaluated comparator and validates the arithmetic
and spike emission; it does not regenerate noise. P42 perturbs
only the existing basal attack time constant under matched
read-only owner restore. No transfer of biological parameter
values, no production activation.
