# Causal native position-credit sensitivity from matched early and mature states
**A stable local tradeoff is verified on exposed states.** Across both seeds and both historical boundaries, raising onset's nominal share from .65 to .75 increases the actual absolute onset margin in 12/12 matched source/history rows and decreases the actual absolute continuation margin in 12/12. No tested allocation jointly clears the shared-token absolute margin across all histories. This is a local discrete bracket result, not a proof over all possible shares, and motivates testing directions of W beyond scalar budget.

## Match and accounting
12 independent physical replays: 302/304 × completed prior fast history after wave2 or8 × one real joint wave with onset share .65/.70/.75. Exact published historical prefix receipts (gain, direction and actual read SHA, update path), checkpoint W and owner SHA and all prior boundary query logits verified; each three-arm group matches complete captured native state, RNG and actual before-query receipts. Same native 50,257-token vocabulary and prior token paths. Actual one-wave W writer gains changed only for garden in its two different positions; other targets/EOS and inference unchanged. Owner/vocab unchanged, actual physical query rollback validated, final raw native panel repeat bitwise full logits exact. No cached answer or inference labels.

9,540 actual simulation ticks, 489 scored SLL including repeated prefix. One perturbed wave per arm:84 real target events, 78 scored actual projector writes; all six mature arms have one eventless EOS (302 short terminal position2, 304 long terminal position3), unchanged by share. Early groups all seven events scored. Per group total effective actual W update norm span relative to smallest arm: early302 0.0733%, early304 0.0771%, mature302 0.00610%, mature304 0.00520%; nominal mixed-token total budget exactly one. All 72 crossed shared-token teacher before/post pairs physically eventful; 144 bitwise native diagonal full-logit validations, 144 offline cross scores. Five scalar tests verify arithmetic and eventless handling.

## Behavior: one native wave from the same before state
|Seed|checkpoint|before short/long complete|.65 after|.70 after|.75 after|minimum of 6 mixed-token live full-vocab margins .65/.70/.75|
|---|---|---|---|---|---|---|
|302|2|3/3,0/3|3/3,0/3|3/3,0/3|3/3,0/3|−.0410 / −.0727 / −.0808|
|304|2|0/3,0/3|0/3,0/3|0/3,0/3|0/3,0/3|−.1354 / −.1277 / −.1199|
|302|8|0/3,0/3|1/3,3/3|2/3,3/3|2/3,3/3|−.0375 / −.0298 / −.0221|
|304|8|0/3,0/3|0/3,0/3|0/3,0/3|0/3,0/3|−.2252 / −.2348 / −.2442|

Mature302: when .65→.75, one short onset becomes correct; continuation remains correct all three histories, but its margin shrinks. The best observed one-wave actual result is5/6, not6/6. Before the mature wave all six onset decisions were correct in 302 but full responses0/6; after one joint wave, fewer exact onsets and more complete responses. This demonstrates that transient state and true multi-position/EOS dynamics matter; first-token correctness alone cannot drive acceptance. 304 no complete responses under this tested local bracket at either checkpoint.

## Directional evidence
For each of 24 actual source/history/phase groups, the same-state endpoint response divided by nominal share step .10 is a finite secant, not a differential guarantee:
- Onset full live secants +.0939…+.2175 (12/12 positive). Fixed old read with new W +.0969…+.2292 (12/12 positive). New read with old W response −.00172…+.00003.
- Continuation full live secants −.4215…−.1481 (12/12 negative). Fixed old read with new W −.2360…−.1482 (12/12 negative). New read with old W response −.3260…+.01646.
- None of 24 actual three-point responses nonmonotone; strongest rival stable within every three-arm group. One actual winning ID switches (302 mature short outside-weather history), as expected near margin zero. Eventfulness of measured mixed teacher positions unchanged. The actual scalar direction changes both phases in opposite senses even when actual norm is extremely close. 
- Early302 third-history continuation has particularly coupled state response: full secant −.4215, fixed-read W-only −.1591, old-W/new-read −.3260, plus interaction. This makes fixed W-only prediction incomplete. No actual old-W inference transplant or counterfactual rollout; crosses are arithmetic over real observed states.

[Early detailed result](EARLY.md), [numeric paired receipts](summary.json), [reproduction](REPRODUCE.md). These are exposed source/history repetitions, not independent samples or proof of a universal derivative. No tested arm satisfies all six mixed-token full-vocab positive margins, let alone full response qualification, so no scalar allocation promoted. A separate [multiclass feasibility](geometry/RESULTS.md) diagnostic asks whether another W direction exists under frozen actual reads, rather than blindly tuning phase ratio again.
