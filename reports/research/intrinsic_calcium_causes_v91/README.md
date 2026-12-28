# V.91: actual native calcium-clearance intervention, AHP and membrane recovery

Primary sources: [Calcium Coding and Adaptive Temporal Computation in Cortical Pyramidal Neurons](https://www.cns.nyu.edu/wanglab/publications/pdf/wang1998.pdf), Wang 1998; [Relationships Between Intracellular Calcium and Afterhyperpolarizations in Neocortical Pyramidal Neurons](https://journals.physiology.org/doi/full/10.1152/jn.00583.2003); [Photolytic Manipulation of Ca Reveals Slow Kinetics of Potassium Channels](https://pmc.ncbi.nlm.nih.gov/articles/PMC6782703/). Native computational intervention, not direct biological calibration.

V83 onset threshold shift persisted late but pre-reset membrane shifted too, so spike-rate gain collapsed. Isolate existing native calcium-clearance control (scale1/2/4) alongside 0/+8mV comparator shift, drive1.1/2.5/5, actual native pool sizes8/24/128, fresh seeds1847/1861, matching each stimulus/gain. Default theta homeostasis remains. 108 arms, 97,200 actual physical steps, 5,184,000 cell-ticks. Warm400, onset50, settle150, late150, recovery150. Clearance and shift only during intervention; actual comparator/refractory accounting each tick. Record observed Ca/AHP/ATP/voltage/reset, not assumed physiological attribution.

Selected +8mV late-phase means across widths/seeds:
| Current | Clearance | Rate | Ca | AHP conductance | ATP | Gap |
|---:|---:|---:|---:|---:|---:|---:|
|1.1|1|.0006|.613|.0491|.996|3.47|
|1.1|2|.0034|.518|.0414|.995|2.60|
|1.1|4|.0049|.483|.0386|.993|2.37|
|2.5|1|.0022|.943|.0755|.993|3.63|
|2.5|2|.0047|.882|.0706|.991|3.14|
|2.5|4|.0084|.839|.0671|.987|2.92|
|5|1|.0052|1.915|.1531|.985|2.96|
|5|2|.0090|1.851|.1481|.981|2.78|
|5|4|.0180|1.780|.1424|.972|2.60|

Causal clearance intervention reduces Ca and AHP, increases late firing at ATP cost; even no-shift current5 rises .0034→.0118 from clearance1→4. +8mV current5 late rate .0052→.0180; reset drop per spike 9.19→9.33, not reduced. This supports a Ca/AHP contribution to late suppression without uniquely excluding other metabolic/voltage mechanisms. Maximum individual measured target fraction .5833, **no arm reaches target**, and recovery rates near zero for high drive/+8/4 after release. Do not globally increase clearance or threshold shift to force rate. Next assess closed-loop drive-dependent bounded calcium controller with ATP/withdrawal constraints and actual recurrent behavior. No production parameters modified.

Reproduce: python tools/probes/deep_research_v_intrinsic_calcium_causes.py --output-dir reports/research/intrinsic_calcium_causes_v91.
