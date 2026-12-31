# Y279 — observed target state supports next-event prediction, history gate fails

Exploratory fixed protocol applied to already recorded Y272 physical histories: 228/228 paired sign interventions have a reference event and two subsequent target events at matched actual times. Original 3,648 native ticks reused; **no additional native ticks**. Predict second target event after observing first target event at the known same gain. No conditional claim about predicting the first target event or semantic knowledge retrieval. All source/phrase splits unchanged.

| Seed | History intermediate MSE | Best alternative | History held MSE | Best alternative | Last-only held / direct-input held |
|---|---:|---:|---:|---:|---:|
| 21701 | 3.1027386e-07 | last 1.4542969e-07 | 6.5929094e-07 | sham 4.2402693e-07 | 5.6647702e-07 / 1.5999553e-05 |
| 21703 | 3.0402306e-07 | shared 1.7049065e-07 | 2.1621562e-07 | shared 1.5184606e-07 | 3.340093e-07 / 1.6955691e-05 |
| 21707 | 1.2918682e-06 | last 4.6079443e-07 | 2.1177595e-06 | last 1.9923782e-07 | 1.9923782e-07 / 1.3138188e-05 |

History candidate does not qualify on any seed; in particular earlier observed reference history can worsen prediction. A simpler already-observed target-state residual predicts next event much better than the direct input-only control on held entities in all three seeds (28.2×, 50.8×, 65.9× lower MSE for last-only). This is promising for *local physical event propagation*, conditional on actual first target state, not evidence that the earlier gain transport problem is solved. Compare strongest shared slope and sham as well; no automatic adoption. Independent SVD audit 960 case comparisons, maximum difference 1.64e−18.

Next: fresh physical trajectories with additional target events, strict source-disjoint calibration, compare gain-local and shared next-event transition. Evaluate recursive rollout separately from teacher forcing, without tuning on held. [Protocol](PROTOCOL.md), [results](results.json), [audit](audit.json).
