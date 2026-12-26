# Wave35: episode/phase transaction boundaries and exact replay-provenance yield

Base `179baf4`; PyTorch 2.16 CPU, two OMP/MKL threads. No live G3, GPU, checkpoints, Kaggle execution or native lookup/learning-policy changes. The fixes concern known invalid inputs, callback source pinning and retained receipt ownership.

## Reproduced defects on actual baseline methods

| Entry point | Baseline evidence | Repair |
|---|---|---|
| `Hippocampus.swr_replay` default legacy mode | Two selected source rows, errors `.4,.6`, callback reverses bank and alters a CA3 sample: writer sees `[.4,.352]` instead of `[.4,.528]`; intended CA3 transition stays zero. Strict mode already pinned sources. | Before either policy invokes writer callbacks, pin chosen episode identities and CA3 vectors. Selection/decay, direction, transition eligibility and strict/default rule stay unchanged. Returned indices refer to the selected snapshot, not a later mutable list. |
| `Hippocampus.sleep_cycle` | Two individually valid stored episodes (B=1 and B=2); SWR invokes two callbacks and learns `w_ca3_seq[1,0]≈.03`, then REM rejects incompatible batches. State SHA changed despite failure. | Preflight known inputs for both phases before publishing receipt, changing sleep metadata or invoking SWR. Revalidate REM after SWR callbacks that might alter the bank. This is not a rollback guarantee for arbitrary external callback side effects or faults introduced by callbacks. |
| `Hippocampus.swr_replay` | Individually finite FP32 priorities `3e38+3e38` overflow total; before raising, legacy epoch ledger `[0]` changed to `[0,0]`. | Pure preparation of aligned local epoch list/priorities/probabilities; validate before any owner mutation or RNG draw. Commit alignment only after valid selection. |
| `Hippocampus.store_episode` | New language payload accepted terminal receipt with target ID 999 for actual response `[1,2]`, position0. Mutable `cue_sites` list changed stored SHA when caller edited receipt. Missing `event_id` later caused `KeyError` in actual sensory `reinstate`. | Validate terminal position, exact prefix/target and loss-status consistency; validate supplied locator fields and nonempty onset event identity; own a deep copy of receipt. Optional historical locator fields may be absent, but contradictions at new write are rejected. No blanket rewriting of existing historical receipts. |
| `DualHippocampus.tick` | Actual DHT lookup `[0]` produced output list also held by `_language_recall`; appending 999 to returned list changed owner runtime SHA and made IDs/scores disagree. | Owner retains copies of recall identity and score lists. |
| `DualHippocampus.language_evidence` | Two legacy payloads claiming the same live DHT ID produced two contradictory positive token votes; a future-dated cached recall was accepted as prior evidence. | Abstain for missing, contested, unnormalized decimal-string legacy ownership; detect malformed recall receipt, require nonnegative recall age without changing the existing TTL units. Diagnostic now distinguishes unresolved ownership/nonfinite cosine. Existing explicit repair remains the way to normalize old pointers. Single-owner wrong-address legacy claim still requires explicit address migration/audit; no expensive new per-token address regeneration. |

## Verification and cost

Broad targeted suite: **264 passed**. Follow-up suites: 92 passed and 79 passed (overlapping, not summed). Includes actual native training receipt contract tests, integrated hippocampus and replay provenance. Final tests include callback reversal under both directions; combined-phase preflight with gate open/closed; invalid priorities before owner/report mutation; true sensory reinstatement after caller receipt edit; actual `Dual.tick` output alias rejection; stale/contested including decimal-string owner; future TTL rejection; exact conditional sampler diagnostics.

Matched old functions (`git show 179baf4`) on actual valid fixtures: 20 public Dual waking ticks alternating learn/read-only output + complete final runtime SHA exact; eight real terminal payload stores and valid token evidence/diagnostic SHA identical. 8 alternating matched full-state/report pairs for REM512 and combined sleep512 all exact. REM now packs previously independent scalar EC-activity reductions into one host receipt (same reductions/order/values), CPU median 80.014→54.889 ms (1.46× on this concurrent workload). Combined sleep safety now checks REM before potentially mutating SWR, then rechecks if callbacks were invoked; CPU median 40.181→46.100 ms (0.87×). The additional safety has measured cost; no claim that the combined path sped up. GPU synchronization savings are not measured. No whole-organism performance claim.

## New offline analytical diagnostic: expected provenance yield of the native sampler

`audit_swr_provenance_expectation` in `ziwago/memory/address_diagnostics.py` integrates over every native seed index without drawing from the organism's RNG. It uses the actual native priority preparation and shared `_swr_window` (unchanged direction/window rule), and tests each consecutive selected pair against existing strict chronology. It reports the probability distribution over selected windows, expected eligible/proven/blocked transitions, probability of any proven transition, and independently the count of attested adjacent pairs resident anywhere in the bank. No change to owner state, epoch ledger or weights.

For seed weights `p_i`, native selected window `W(i)`, and attested-transition count `g_i` under the strict rule:

```
E[G] = Σ_i p_i g_i
P(G>0) = Σ_{i:g_i>0} p_i
E[eligible] = Σ_i p_i max(0, |W(i)|-1)
```

Normalize positive multinomial weights mathematically; group identical windows and sum in stable Python FP64. This is a conditional expectation from the actual current bank and selection rule, not causal origin or replay benefit.

Actual synthetic four-row fixture stored through `Hippocampus.store_episode`, two attested trajectories with consecutive physical ticks and known source SHA, k=2, priorities `.4,.5,.6,.7` with uncertainty `.1`:

| Storage order (fixture only) | Proven pairs anywhere in bank | E[proven] forward | reverse | auto |
|---|---:|---:|---:|---:|
| A0,B0,A1,B1 |2|0|0|0|
| A0,A1,B0,B1 |2|0.729167|0.770833|0.729167|

The first order has zero probability of strict-mode transition learning despite two observed transitions in memory. All computations preserve full state SHA; actual selected strict-mode windows and their accepted counts agree. The second row is an isolated reordered reference fixture, **not** a migration plan or default trajectory policy. It shows why raw replay count alone can hide zero scientifically valid transition credit.

Future *external* experiments can measure this expectation per same-source checkpoint and separately evaluate retention/free-language output after matched replay budgets. If `g_i` has some positive support, a candidate constrained reweighting can trade native priority against expected strict yield without inventing causal transitions: minimizing `KL(q||p)` under `E_q[g]≥τ` gives exponential tilting `q_i ∝ p_i exp(λ g_i)` (λ≥0, selected to meet the feasible target). If every native window has `g_i=0`, no reweighting of this support fixes the missing transitions; only a separately validated candidate window construction through attested trajectory links could. This is a proposal for analysis/simulation, not implemented in the living scheduler.

Do not equate stricter chronological attribution with a general biological constraint on sleep recombination. Foster & Wilson, [Reverse replay of behavioural sequences in hippocampal place cells during the awake state](https://doi.org/10.1038/nature04587), observed reversed recent sequences. Gupta et al., [Hippocampal replay is not a simple function of experience](https://doi.org/10.1016/j.neuron.2010.01.034), also observed nonlocal/novel shortcut sequences, supporting a distinction between observed-transition attribution and constructive hypothesis/recombination. This evidence does not establish a language-generation benefit for Lane1. Native REM associative bridge policy and default legacy SWR rule remain unchanged. Preserve observed provenance separately from generated associative hypotheses; validate hypotheses using native closed-loop retention and task success before expanding learning rules.
