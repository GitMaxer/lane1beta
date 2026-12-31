# M96 — adaptive group recruitment thresholds selected on independent CAL
Same HAPT actual grouped physical teacher/student, independent physical TRAIN3/CAL2/HELD6 participants, same 4 panels M94. Probe quantiles of actual CAL predicted local voltage perturbation bound (not fixed arbitrary .25mV); select maximum resource reduction subject to full CAL spike+Mesh exactness. Separate approximate policy allows CAL Hamming≤.001 and Mesh MSE≤1e-6. Inactive groups physically receive stock 64D truncated input; keep active group's full source M, no redistribution. HELD evaluated without refit.

adaptive: 124/124 exact held actual spike+Mesh; 496/496 active rich groups, average Hamming 0, average Mesh MSE 0.
approximate: 124/124 exact held actual spike+Mesh; 496/496 active rich groups, average Hamming 0, average Mesh MSE 0.
fixed_top2: 20/124 exact held actual spike+Mesh; 248/496 active rich groups, average Hamming 0.00287794, average Mesh MSE 0.000166814.

Calibration exactness not formal event guarantee and HELD deviations matter. No measured native full Flat cost/energy claim. JSON M96_CALIBRATED_MICROFIELD_RESULTS.json.
