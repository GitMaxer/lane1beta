# ZANO RFC-28: Reachability-Calibrated Action Ranking & Metabolic Trust-Region Fiber Transport
Frozen prospective research protocol, 2026-12-30. Parent RFC27 commit
635d2c70f08815c85783cb624c0520ec68861ede / draft PR #100.
Research-only native integrated Flat fixture (3x128 cells, 64 input, four action
axes, six physical ticks); no production writes, model migration, G3/GPU,
biological dose, language or online autonomy claims.

## Motivation and falsifiable hypotheses
RFC27 completed 640 physical arms / 3840 native ticks. Event transport
reduced held forward E by 31.18% vs stale, but increased realized E by
15.50%; equal-probe event vs ungated worsened both. Post-hoc cross-plan
rank correlations: bilinear +.3583, transport -.275, event -.25.
All 12 held targets detectable; all local certificates failed.
RFC28 does not tune those failed gates. Instead it separates accuracy of
the forward effect estimate from ordering of physically reachable actions.
Research hypothesis: calibration on same-dose action neighborhoods, using
cross-fitted pairwise ordering with empirical trust-region risk, improves
held panel ordering AND realized inverse error. Negative is a valid outcome.

## Native matrix
Fresh DEV owner 2801, HOLD 2803,2819,2833. Same explicit fixture vocabulary,
different source from RFC27: scene6 delta gives alpha, two annotated roles.
All fixed phase 2, one 6-tick action. Same source-role hash across states and
owners; target response is actual node-grounded OFF-subtracted mesh effect.
Chemical coordinates known from controlled intervention:
ATP multiplier=1-.15*a, Ado increment=.12*b. Four corner anchors as RFC27.
Fresh target interiors cross=(.25,.75) and high=(.75,.75); no extrapolation.
Exported state masked ONLY at ATP/Ado paths must match within each owner.
Exact anchor restore, source, owner, clock, sensory baseline, comparator
evidence and repeat checks continue RFC26/27 contracts.

Per corner: same 22 fixed non-OFF probes plus OFF and repeat.
Per interior: same six non-OFF paired probes + OFF and repeat; fit RFC27
Transport and prior variants without any panel or role outcome.
New action shell: all signed permutations of (1,2,3,5)*.18/sqrt(39);
novel L1 distance floor .025 to old fixed/sparse/validation coordinates,
384 points; algorithm coordinate-only maximin normalized squared chord
distance, round only choice priority at 12 decimal places. First index 0,
stable smallest tie; first 24 chosen anchors, next 8 held panel, remaining
352 novel inverse candidates. Disjoint shell groups verified exactly.
Every shell/reference/selected/wrong-role action squared input dose .0324
(tolerance 1e-14), L1<=.36. Reference direction from explicit source role,
same common dose; no exact reference equals any shell coordinate.

## Local operators and cross-fitting
Let measured target anchor effects Y_i=F_native(u_i)-F_native(OFF).
Four variants of a local secant predictor for shell action u are
  G_m(u)=F_m(u)+sum_i w_i(u)*(Y_i-F_m(u_i)),
where F_local=0, F_bilinear, F_transport, F_event_transport from frozen
RFC27; w_i Gaussian weights on K=4 nearest measured anchors, width .40
in chord distance / L2=.18. Nearest order rounds distances only for stable
ties at 12 decimals. Folds split the 24 maximin-order anchors into four
groups by index modulo 4; fit each fold on the other 18, withhold ALL six
fold outcomes. For each of six held targets y_t, rank the five other held
actions by RMS distance of model-predicted effect to true y_t, compare to
true measured distances to y_t. Both pseudo target and all pseudo candidates
are absent from the local model fit. Non-tied true pairs only; forecast
ties=.5, tie tolerance 1e-12. Aggregate all non-tied pairs. A real role
target is never used in cross-fit or model selection.

Select forward_variant by minimum OOF RMS, rank_variant by maximum OOF
pairwise concordance, ties by OOF RMS and frozen variant order. Rank
priority rounded at 12 decimal places for deterministic selection.
No tuning on DEV, HOLD, panel, or roles. Train every state before panel or
reference acquisition. Candidate prediction and trust evidence fixed.

RankTrust: risk(u) = weighted anchor OOF residual RMS for rank_variant +
.25 * mean RMS disagreement between its predictions and four local variants.
Empirical risk proxy, NOT rigorous bound/probabilistic confidence.
Trust iff nearest anchor chord distance <=.80 AND risk<=1.5*max(.001,
90th percentile OOF anchor residual). Score=predicted absolute RMS +
.5*risk; trusted candidates always outrank nontrusted ones. If no trusted
candidate, execute the best untrusted candidate for diagnostic only, never
permit it. No off-shell search, no variable dose, no outcome-feedback
refinement within a role query, no extra candidate trials for new modes.

Modes:
- bilinear and event_transport: unchanged RFC27 prior diagnostic, on same
  novel candidate pool; they don't use extra shell observations in fit.
- shell_forward and shell_rank: identical 24 anchors and priors, choose
  variant by OOF forward RMS vs OOF rank. No risk penalty.
- rank_trust: same rank_variant and data, trust-first + empirical risk.
The two latter comparisons isolate rank-vs-forward and trust-vs-rank;
all shell methods have identical acquisition and inverse repeat budgets.
No claim of total probe/compute reduction: 24 extra shell probes/state.

## Held validation, execution, criteria
Eight panel shell actions per interior measured after fit; no panel target
outcome participates in selection or scores. Panel predicts held forward E
and held role ranking concordance against real role reference goal (panel
has 28 pairs per role before ties). Same panel for all; score ranking for
rank_trust includes trust-first and risk. Only panel forward validation
quality and proximity qualify certificates AFTER candidate choice.
Each model chooses one novel action by minimum score with stable catalogue
tie, executes it twice, and reuses actual other role action as same-dose
wrong-role control. Reference and weak-target diagnostic arms never grant
authority. All 5 modes execute every proposal, even unpermitted. Frozen
role thresholds RFC27: target RMS>=.001, independent local validator
relative <=.5 and L1 proximity<=.35, predicted relative<=.4, realized
relative<=.5, wrong-own>=.15, exact repeat, protected mesh<=.10,
ATP deficit<=.05; rank_trust requires trusted. Pair distinct/gate as RFC27.
Report weighted all-target error + detectable-only, including weak
absolute residuals; detectability is engineering floor not empirical noise.

Primary comparison rank_trust vs shell_forward independently requires:
+0.10 absolute panel concordance, >=10% reduction in weighted realized error
both all and detectable targets, >=half held roles detectable and panel
rank evaluable, no fewer role gates, exact all repeats, all selected
rank_trust candidates trusted, equal dose, mean native ATP deficit no more
than comparator+.001. Same predeclared comparison vs shell_rank and
bilinear diagnostic (the latter does not consume shell observations).
Forward E is diagnostic not an acceptance objective. A better rank
score without realized gain is NO-GO. Split reporting and fixed finite
matrix, no inference of population significance from repeated arms.
Shadow-only evidence requires two independent held owner roots with full
pair gates in both interiors; no runtime promotion even on PASS.

Expected 4*24 +2*(2+6+24+8+2+20)=220 arms/owner, 880 arms / 5280 ticks.
Raw replay checks exact declared program, source baseline, state anchors,
owner, complete arm set and decisions. All outputs private evidence except
aggregate PR report if authorized.

## Reproduce
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest discover -s experiments/knowledge_core_unification/reachability_rank_transport -v
python experiments/knowledge_core_unification/reachability_rank_transport/native28.py --out rfc28-native.json
```
Python3.12, numpy==2.3.5, torch CPU==2.6.0 and repository dev deps.
