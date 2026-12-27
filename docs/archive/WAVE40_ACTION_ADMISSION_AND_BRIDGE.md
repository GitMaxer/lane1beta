# Wave40: action request admission and continuous-crossing research

Baseline `eaf2911e40064092ed7d88f0cdbca49d07b4c025`. Independent CPU tests, no GPU, no checkpoint mutation; the fixed Wave28b trainer is untouched.

## Reproduced defects

On the baseline all **13** new tests failed. An invalid mutable decision budget was converted/used after publishing the action request, including NaN and fractional values. A first-tick rejection erased previous evidence/accumulator or replaced context. Driving an already torn owner also published/cleared request state. Complex values were silently projected to real at the facade and direct physical sensory boundary. `IntegratedOrganism.settle` cast nonboolean `learn` values to bool before the strict contextual gate, consuming a real physical ticket and potentially changing plasticity.

Fix: preflight mutable config and fail-stop at the facade before any proposal; reject nonreal/non-strided evidence before casting; restore previous provisional request if the first physical tick rejects without mutation. After a truly torn/committed path retain the established fail-stop/cleanup contract. Validate explicit and owner learning switches before settling. Direct physical tick validates real dense input before numerical projection. No FIFO or changed valid action dynamics. 132 targeted CPU tests passed (including 13 new). Direct malformed physical evidence is not silently projected into another signal.

## Research instrument: conditional crossing envelope

This does **not** change the native sampled commitment rule, random draws, clocks, dwell policy or default sigma=0. It is not a GPU benchmark, real G3 or a claim that the sampled threshold is physically wrong. It answers a research question if one later wants to compare coarse versus fine stochastic observation windows.

For one eligible accumulator with fixed upstream input/threshold over interval T, no hold/sleep, write

`dX=(mu(t)-lambda X)dt+sigma dW`, `mu(t)=D(1-gpi(t))`, `D=drift_gain*normalized_evidence`.

The native affine lowpasses stay in [0,1] under valid initial states. With rate `r=1000/tau_gpi_ms`, `0<=mu<=D`, `|mu'|<=D*r`. Use the time transform `q(t)=(exp(2 lambda t)-1)/(2 lambda)` (q=t if lambda=0). After removing deterministic mean m(t), `exp(lambda*t)(X(t)-m(t))` is sigma times Brownian motion in q-time. In q coordinates a threshold h becomes boundary `b(q)=exp(lambda*t)(h-m(t))`.

`b' = exp(-lambda*t)(lambda*h-mu(t))` and `b'' = exp(-3lambda*t)(-lambda*(lambda*h-mu(t))-mu'(t))`. Thus `|b''| <= M = lambda*max(|lambda*h|,|lambda*h-D|)+D*r`. The deviation of a twice differentiable function from its secant on [0,Q] is at most `delta=M Q^2/8`. Given observed endpoints x0,xT, the transformed boundary gaps are `g0=h-x0`, `gT=exp(lambda*T)*(h-xT)`. For a Brownian bridge under a straight line the reflection-principle crossing probability is `p=exp(-2*g0*gT/(sigma^2 Q))` (1 at/above the barrier). Applying this formula to gaps shifted by +delta and -delta gives mathematically conservative lower/upper bounds under the model. The implementation uses FP64 arithmetic, not interval-arithmetic certification. It refuses zero sigma or unrepresentable scale; no extrapolation to multiple competitors, changing thresholds, closed-loop action decisions or spike event skipping.

Example with native-scale parameters h=.04, lambda=2/s, D=5/s, r=100/s, hypothetical sigma=.02, x0=xT=.0398:

| Observation window | Analytic lower | Secant | Analytic upper |
|--|--:|--:|--:|
| 0.25 ms | .43509 | .44933 | .46374 |
| 1 ms | .70591 | .81873 | .91157 |
| 4 ms | .14997 | .95123 | 1.0 |

These are **conditional** on two observed endpoints close to threshold, not population-level rates. At 1 ms and the deterministic mean from the real `_integrate` fixed-input fixture, 30,000 simulated conditioned Brownian skeletons (64 equal-t subintervals, exact Gaussian q increments) evaluated finer shifted-line bridges: lower .8135447, upper .8135970, Monte Carlo SE .002104 each. This agrees with the coarse envelope and demonstrates an informative risk interval near a stochastic threshold; it does not establish a native event was missed. Seven standalone diagnostic tests passed, including exact Brownian constant-drift limit.

Possible next research: use as read-only uncertainty evidence for choosing fine/coarse *experimental observation* spacing, measure false-commit and missed-threshold event risk with held input and known path, then verify actual native state/energy/retention. Never skip physiological ticks or modify the G3 decision policy based on a conditional synthetic probability.

Primary references: [Morrison et al., exact subthreshold integration with continuous spike times](https://pubmed.ncbi.nlm.nih.gov/17134317/); [Exact simulation of Brownian motion/bridge first hitting times](https://www.sciencedirect.com/science/article/pii/S0167715222001754); [Beskos & Roberts, Exact simulation of diffusions](https://doi.org/10.1214/105051605000000485); [time-varying decision boundaries and optimality](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990589/). These support the general numerical/research direction, not a result on Lane1.
