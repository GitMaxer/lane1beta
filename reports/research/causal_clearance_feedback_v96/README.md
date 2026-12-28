# V.96: actual bounded causal clearance proposal with ATP/drive guard

Research-only extension of V91 Ca/AHP intervention. Primary sources [Calcium Coding and Adaptive Temporal Computation in Cortical Pyramidal Neurons](https://www.cns.nyu.edu/wanglab/publications/pdf/wang1998.pdf), [Relationships Between Intracellular Calcium and Afterhyperpolarizations](https://journals.physiology.org/doi/full/10.1152/jn.00583.2003). Native biological analogy only. V91 fixed clearance improves rates with ATP cost but fails target. Here propose next-step clearance1+clip(2*(Ca-.6),0,3)*ATP reserve, bounded ≤4, filtered tau20; observed mean ATP≤.97 or no drive resets proposal to1. No forced spike, no future input, no alteration of actual native theta state. Comparator shift8 as independent explicit fixture arm. Fresh actual native pools8/24/128, seeds1933/1949, bursty/current input, stock/fixed4/gatedCa and same three with shift8. Warm400,tail200,withdrawal200,return200. 72,000 actual native pool steps,3,840,000 cell-ticks. Native comparator accounting checked each step.

| Width / drive | Stock tail | Fixed4 | Gated Ca | Shift8 | Shift8 + fixed4 | Shift8 + gated Ca |
|---|---:|---:|---:|---:|---:|---:|
|8 bursty|.0069|.0138|.0081|.0134|.0281|.0144|
|8 current|.0022|.0056|.0019|.0031|.0106|.0059|
|24 bursty|.0063|.0145|.0084|.0106|.0236|.0115|
|24 current|.0013|.0047|.0013|.0027|.0090|.0049|
|128 bursty|.0057|.0141|.0097|.0084|.0221|.0089|
|128 current|.0013|.0040|.0013|.0024|.0084|.0042|

All mean tail rates below targets .05/.03. Guard reduces bursty shift+fixed4 rate gain and ATP depletion (e.g 8/24/128 tail mean .952/.954/.955 fixed vs .970/.971/.969 gated), but does not restore target. ATP guard is population-mean observation, not a hard per-cell minimum; actual gated shift bursty minimum ATP means .960/.964/.961, below floor. All mean withdrawal rates zero, return bursty shift arms overshoot targets; gated Ca alone does not overshoot on these mean conditions. A simple mean reserve guard cannot guarantee per-cell ATP or recurrent stability. No parameter promotion, no default activation. Further investigate heterogeneity, per-cell budget or recurrent circuit behavior under bounded local constraints. Test_research_ca_clearance_feedback.py 2 passed.

Reproduce: python tools/probes/deep_research_v_causal_clearance_feedback.py --output-dir reports/research/causal_clearance_feedback_v96.
