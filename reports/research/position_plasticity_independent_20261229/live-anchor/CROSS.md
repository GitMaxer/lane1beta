# Crossed actual live W/read audit: joint state drift breaks retention

Four exact native wave2 replays, both 302/304 seeds, previous direction and dose-matched sham. Entire prior scalar receipt JSON equality verified. For each of 84 eventful correct-prefix teacher position pairs, use actual observed pre/post physical decoder features and actual full W. Diagonal logits are SHA-identical to native receipts (168 checks); both crossed logits are offline calculations only (168 additional full 50,257-column scores). No read/weight substitution or write in inference. Four replay arms use 2,720 physical simulation ticks, 84 SLL from repeated native training, including prior checkpoint prefix; no unique cases claimed. No user state, reserved corpus or GPU. All alternate histories are evidence only.

Of eight formerly correct teacher positions lost across these replays, seven have positive margins under old-read/old-W, old-read/new-W and new-read/old-W, but negative when both changed. The remaining 304 direction late P in history2 already fails under old-read/new-W. This is diagnostic evidence of coupled drift, not an intervention that proves causal biological mechanism or future answer acquisition.

|Actual position|Old/old|Old read/new W|New read/old W|New/new|
|---|---:|---:|---:|---:|
|302 direction short onset G, history2|.03909|.07968|.04648|−.01677|
|302 sham same|.03909|.04557|.04647|.01099|
|304 direction long onset Q, empty|.14354|.10000|.11008|−.04882|
|304 direction long onset Q, history1|.14132|.10594|.10554|−.04196|
|304 direction long onset Q, history2|.13779|.11763|.11174|−.08460|
|304 sham long onset Q, empty|.14354|.16748|.10974|.09334|
|304 direction long P, empty|.27096|.29160|.13439|−.14918|
|304 direction long P, history1|.24880|.27141|.07870|−.17072|

Rows compare target against the true strongest rival of each crossed full-vocabulary score, so max-rival switching is nonlinear. For a fixed **final** rival, contrast is exactly decomposable: for 302 lost onset against final P, W-only −.05378, read-only −.06012, interaction −.07390, net −.18779; sham same fixed rival W-only −.07956, read-only −.06008, interaction −.02039, net −.16003. At 304 empty long onset against EOS, direction components −.32666, −.14793, −.00088, net −.47548; sham −.14428, −.14448, −.04455, net −.33332. It is not necessarily a giant bilinear interaction term: two individually tolerable component losses may exceed the absolute margin together. At 304 long empty P against EOS, interaction −.18515 is consequential; read-only −.25563, W-only −.09842. Actual read cosine .9373–.9587 at selected failing positions is insufficient to guarantee stable absolute margins.

Implication: static frozen-read optimization is too narrow. Need a causal eligibility memory sampling actual training trajectories and/or explicit representation stability and absolute-margin headroom. It is not justified to train on alternate evaluation history reads. The online-bank experiment in this cycle tests only prior genuine training writes. All cross results are offline diagnosis with native trace provenance, not native replay under crossed state.
