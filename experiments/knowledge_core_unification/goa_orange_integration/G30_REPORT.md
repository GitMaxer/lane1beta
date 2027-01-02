# G30 – independent real synchronized multimodal context weights

Banos, Garcia & Saez (2014), MHEALTH, UCI, CC BY 4.0,
https://doi.org/10.24432/C5TW22. Official archive SHA256
16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0.
Only chest/ankle/arm accelerometers and labels read; ECG ignored.
Four nonoverlap 2-second windows per annotated activity per participant,
480 total. First second observed 3×6D mean/std geometry; next second
measured task-device relative physical distances (not intervention,
clinical interpretation or language). 10 participants, 8 repeated split
seeds, FIT5/CAL2/HELD3 disjoint actors, whole activity omitted FIT and CAL.
Repeated triplets grouped by actor, near ties explicitly omitted.

FIT-only learned 3×3 discrete simplex weights (0,.25,.5,.75,1), compared
with strong same-device, uniform, FIT-best one-factor and full 18D diagonal
relative metric, same feature and observed triplet budgets. CAL promotion
requires >3pp gain and improvement on both CAL actors (only two,
not general guarantee). 16,568 held triplets, **0/8 promotion**.
Same-device one-hot dominates all8 CAL panels; median selected/strongest
control HELD agreement .87918. Learned grid retained72B and on average
1.33 active factors, but did not justify adding reads/complexity relative
to same-device. The direct same-space task is strongest when available,
which motivates separately testing cross-device missing-source cases.
No HKB authority, native or general causal result.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_mhealth_context --mhealth /path/to/mhealth.zip
