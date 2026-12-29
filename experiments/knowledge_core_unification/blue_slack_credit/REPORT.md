# Blue05D — all-vocabulary decision margin slack on observed native train reads

Source old post-A actual train reads and logits, new final-B native correct train first/STOP reads and logits from typed OFF seed3013 (Blue03C) and 3089 (Blue04 stock). 32 old and 32 new reads per cohort, three repeats of 32 fixed B observations; 96 diagnostic steps. Simulated CE error from actual *terminal* B score, constant .1 diagnostic gain. No owner/W access, no native updates or held reference fitting. We propagate old static scores only; this demonstrates feasible local geometry and not native acquisition.

| Seed | Direction | Old static refs /32 | Mean new gradient alignment (stock=1) | All-vocab half margin reserve |
|---|---|---:|---:|---|
|3013|stock|32|1.000|no|
|3013|protected|32|.584|yes|
|3013|norm-compensated|32|.760|yes|
|3013|slack|32|.947|yes|
|3013|slack-compensated|32|**.977**|yes|
|3089|stock|18|1.000|no|
|3089|protected|32|.594|yes|
|3089|norm-compensated|32|.770|yes|
|3089|slack|32|.885|yes|
|3089|slack-compensated|32|**.948**|yes|

Unlike locking all old score coordinates, allow a bounded parallel component only when every currently measured old TRAIN per-competitor margin remains at least half the initial margin. This uses all 50,257 columns, not selected targets. Norm compensation capped 1.5 and never exceeds original read norm; alignment measures x·y/||x||², not a measured loss. Both seeds preserve 32/32 static references, capacity to move along new read increases from .584/.594 to .977/.948 alignment. Mean alpha .855/.702; every reserve check holds in float64 simulated score evolution. Existing real native Blue04 rejected a pure projection as sufficient for acquisition; this motivates a bounded actual writer candidate Blue05E rather than extrapolating detached success.

Conceptual grounding: [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html) (Farajtabar et al., AISTATS 2020) restricts gradient movement to avoid changing past outputs; [Gradient Projection Memory](https://arxiv.org/abs/2103.09762) (Saha et al., ICLR 2021) derives subspaces from recorded activations. Here the exact rank-one local native W seam enables a different, all-vocabulary margin-slack hypothesis. Dynamic native input drift and physiological events are not constrained by static reference certification.
