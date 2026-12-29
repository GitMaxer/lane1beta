# Native train/retrieval trajectory: grounded afferent field is the main observed gap

**The five transfer-dominated failures on seed 304 originate in mismatched physical event-side read geometry, concentrated in grounded, zone-specific afferent field support, not in the small change of E/T coding matrices alone.** The sixth (302 early G) also has insufficient local training-read margin and is a distinct case. All previous 18/24 free answers reproduce exactly; this is a localization study, not a new training candidate or extra free-answer acquisition.

## Exact instrumentation and controls
Four prior online-nearest native replay states (exposed seeds302/304×wave2/8, one further joint wave); whole prior scalar receipt JSON equal, all native response decisions, actual writer/owner and full-logit hashes equal. Save transient observations at actual final-wave training forward (before the native learning call) and final teacher correct-prefix query, with identical case, token prefix, position, target, recorded read digest. Capture actual context vectors at their source: query pole, syntax, previous token, readout, episodic, TDR, CA3, normalized mix, transmitted input; actual grounded field, final Mesh source labels, masked population ticks, prior SLL history, E/T at forwarded state, raw read. Final W copy is evaluated only offline; original native learning and inference unchanged. Coincidence-v1 exact read reconstruction from real field, population, history, E/T is bit-identical for all **168 reconstructed read observations** (84 repeated train/eval position comparisons), 78 genuinely eventful pairs; six train-side missing-event comparisons excluded from physical hybrid analysis. No fabricated events. All 78 eventful training-read margins on the captured final W independently match the actual last native bank write ledger within 2e−5. All 84 actual teacher scores match the original full 50,257-column receipt. All six free first errors SHA-identical to their correct-prefix teacher scores. No inference patch, eval fitting, raw tensor upload or new weight installation.

## Earliest observed divergences and fixed-W decomposition

|Seed / checkpoint; long position, history|Train-read margin at final W|Live margin|Transmitted input cosine|Grounded field cosine|
|---|---:|---:|---:|---:|
|302/2 G, h2|−.01365|−.01283|.97349|.00000|
|304/2 P, h0|+.24136|−.04060|.98627|.57483|
|304/2 P, h1|+.24136|−.05898|.98627|.16622|
|304/2 P, h2|+.24136|−.02737|.98627|.35065|
|304/8 G, h0|+.11212|−.08055|.94923|.00000|
|304/8 G, h1|+.11212|−.06421|.94923|.01858|

All relevant train and evaluation token windows have four actual ticks, with real final-source winner events. Actual read cosines remain high (.927–.968), so high latent similarity cannot guarantee knowledge identification. At 304/2, input source query itself changes (.96997 cosine), previous-token vector/TDR remain exact, readout cosine .99996; actual CA3 apical cue norm collapses .999085→0 while episodic cue remains zero. At 304/8, query, syntax and previous-token vectors are byte-exact and CA3 norm remains .999366, but episodic mesh cue changes from zero to unit norm and TDR direction cosine .89568; readout cosine .99994. Those are measured differences, not proof that any one source causes the failure. They precede the large divergence in actual field. At 302/2, query/syntax/previous token/CA3 exact, episodic and TDR cues differ; train and eval G margins both already negative, so cannot classify it as pure representation transfer failure.

Final W and final rival fixed for each pair: decompose exact margin change over afferent [0:64], history [64:128], transition/binding [128:384], population [384:512], rate [512:516]. At 304/2 empty P vs EOS, losses respectively −.11846, −.04743, −.10374, −.01038, −.00195. At 304/8 empty G vs P, −.09235, −.04191, −.06384, +.00445, +.00098. Both show largest loss across event-afferent and binding blocks, not merely temporal population tail. All block sums checked on actual decoder read, residual <1e−5. Four detached packet/encoder crosses for 78 physically valid row pairs. Using earlier E/T on the actual failing eval packet leaves all five 304 live margins negative (−.02893,−.04773,−.01604,−.08847,−.07186); using final E/T on the training packet remains positive. Only changing E/T therefore does not fix them in this tested offline cross.

The 16-combination offline factor attribution (physical grounded field, gated population, prior history, E/T) uses fixed-final-rival margins, exactly reconstructs endpoints (zero reported reconstruction gap), allocates interactions by Shapley. Field contributes −.27020,−.28959,−.24384,−.19324,−.18992 across those five 304 failures; total fixed margin changes about −.282,−.300,−.269,−.193,−.176. Field is dominant in all five, while encoder contribution is small (−.01181…+.00848). This is arithmetic attribution on actual recorded components, not a physical intervention or proof of biological causal sufficiency. It remains meaningful even where a zero/unobserved zone packet makes a hybrid unavailable physically. No raw material introduced into an actual forward.

## Nested field factorization
After observing the field result, two additional exact native 304/2 and 304/8 replays were predeclared with an expanded read-only observer. Whole prior online scalar receipts and all original observer scalar data after removing added diagnostics match exactly. Actual per-tick winning Mesh mass by zone is scattered from actual final-source indices and gated activity; actual zone afferent tensors multiplied and pooled reproduce the native physical field bitwise for **84/84 checks**. Offline 32-combination Shapley attribution separates zone winner mass from recorded zone afferent support, along with population/prior/E/T. Endpoints reconstruct exactly. All five 304 first-error rows:

|State, history|Winning mass cosine|Recorded zone-afferent cosine|Mass contribution|Afferent contribution|
|---|---:|---:|---:|---:|
|304/2, h0|.58449|.49311|+.00872|−.27891|
|304/2, h1|.16820|.49285|+.00524|−.29482|
|304/2, h2|.35454|.49464|≈0|−.24384|
|304/8, h0|.00000|.49014|−.07600|−.11831|
|304/8, h1|.01827|.49105|−.00117|−.18888|

Example 304/8 empty G: actual training winner mass per zone `[0,22.663,0,0]`, actual retrieval `[10.571,0,0,64.598]`. Actual same position, same query, different selected physical carriers. The recorded `zone_afferents` are initialized as zeros for all zones and populated only for active column steps (`moe_cortex.py` zone_afferents allocation/copy). Therefore this factor represents **routed afferent support including zone availability**, not pure continuous direction changes in a fixed receptor. The Shapley decomposition can combine mass with an absent recorded afferent in counterfactual arithmetic (never physically replayed). Do not conclude that winner mass is irrelevant merely because its allocated contribution is small. The strongest supported observation is different physical routing/support and its contribution to the readout; next test must separate selection vs same-zone afferent changes causally.

## Matched-state physical route counterfactuals
At each of the four final states, both canonical prompts with empty history and full correct prefix, four read-only physical modes (all rollback state/W/RNG/clock, no local training, 28 token rows each):

|Mode|Exact native reference logit SHA|Positive teacher rows|Physical event rows|
|---|---:|---:|---:|
|Native repeat (both resets)|28/28|26/28|28/28|
|Training-style component path, all plasticity disabled, same resets|28/28|26/28|28/28|
|Omit SON reset only|28/28|26/28|28/28|
|Omit fast adaptation release only|0/28|24/28|26/28|

At identical final state, direct training-style route (implicit TDR + auxiliary heads) and native wrapper share bitwise predictions in this panel when learning suppressed; not a claim that plastic training dynamics are identical. SON reset no effect on these reads. Removing fast adaptation release changes all reads, rescues neither empty-history 304 failed target and introduces two missing physical events at mature304; it improves their margins −.04060→−.00679 and −.08055→−.06111, but neither becomes positive. Nested observed field relative to actual training read does not recover by no-release (304/2 P field cosine .57483→0, 304/8 G remains0). No global removal recommendation. These are native actual teacher-prefix route probes, not free-response outcomes.

## Decision and next
Preserve existing online memory direction as development reference (18/24 actual free), do not optimize static W further as default. The actionable upstream hypotheses are different for the two 304 checkpoints: early CA3 source disappears before P, mature episodic source appears and TDR context changes before G even with same query; winning zone/recorded afferent support switches. Test causal source ablations and ownership/trace status with true frozen native state and matched physical tick path, compare current source contribution to successful controls before changing source integration. No synthetic source/answer injection. Separately test grounded zone-support robustness via actual lawful training-only recurrence once selection vs same-zone afferent divergence is localized; no eval labels/reads fitted. [Next plan](NEXT.md).

4 original exact replay arms 3,180 native replay ticks plus 512 extra matched-route physical ticks = 3,692 ticks,163 SLL. 2 nested exact replay arms 1,824 ticks/82 SLL (includes repeat route probes). Total **5,516 physical simulation ticks,245 SLL and nine focused numeric tests**, repeated checkpoint recreation and query rollback included; no new weight candidate trained or unique sample claim. Cumulative position-independent research 125,252 ticks/7,317 SLL; including historical Wave26 131,242 / 7,768. No GPU, sealed corpus 305–308, runtime default, PR63 or main edits. [Plan](PLAN.md) · [nested plan](MASS_PLAN.md) · [summary](summary.json) · [nested summary](mass_summary.json) · [reproduce](REPRODUCE.md).
