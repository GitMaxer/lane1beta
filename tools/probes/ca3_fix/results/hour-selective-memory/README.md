# Reinforced one-hour CA3 research cycle, 28 Dec 2026 (17:45–18:45 UTC)
Native spiking language / continual learning. CPU, 4x256 cortical geometry, real public GPT-2 BPE, 50,257 Mesh decoder candidates; exact runtime source a352312e1feddc8a0db04be4af42655a156bafc4, SHA c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a. All changes isolated probe scripts, no default policy or main edits. Fixed hour, no paid/GPU allocation, no private checkpoint/corpus.

## Most important result
After the direct same-pretarget experiment established that actual TDR cue omission affects old and new first-token decisions, the follow-up tested true TDR-off during native B training and complete free generation after the vocabulary expands. On historical consistent 1883 short, stock B360 A4/8 and B4/8 (all pink); intervention A5/8 and B8/8 (blue4/4 + pink4/4, 4/4 lexical heldouts). All responses require actual content followed by learned EOS, all16 first events, no decoder whitelist or target lookup. 72/72 actual B teacher distributions and 96/96 actual free distributions verify TDR count and norm zero, full decoder vocabulary. Old A5/8 (heldout2/4) is NOT a joint-gate pass. This was a real measured mechanism, not default recommendation and not independent fresh efficacy validation.

The exact detached W/read crosses at B360 reproduce native scores in all32 observed pairs. With TDR-off, older A native pre/pre8, Wpre/readpost5, Wpost/readpre8, actual post/post5. New B isolated crosses both0, actual post/post8. All8 learned B onset margins positive (.2224–1.3410). This links actual new-token acquisition with learned W and actual read trajectory, rather than a score mask. Does not create physical counterfactuals.

## Why old retention remains
Native-mode 1885 bank-separate was a fully measured no-op: 216/216 B writes already had exact old domain keys despite free banks. Historical consistent 1885 genuinely admits new addresses: 2/2 separate-bank attempts accepted at B120; all old occupied banks byte exact through all72 B writes. Yet two old heldout free queries (nearest, not exact registered keys) actually route 0→4 after B, exactly the two wrong old outputs (new purple+EOS). The other six old prompts retain old routed bank hashes and exact answers. Both arms stock and separation A6/B6 at B360. This distinguishes memory storage from read routing and suggests the next mechanism should protect stable source-address access, not freeze the old banks or suppress new learning. Direct B360 source diagnosis in 1883: sparse bank-off B0/8, basal/core single-channel off B4/8 unchanged vs stock, true TDR-off A5/B5 onset vs stock4/4 including both new classes. Direct onset calls cannot prove EOS; full TDR-off follow-up above establishes genuine acquisition in this fixed cohort.

## Results by direction
- [Native-mode gate abstentions](native-mode-abstention/): two 1883 A4/8 strict abstentions before B. Previous same-source runs used consistent query transport; initial owner and raw native query/pole exact, chosen query differed. Corrected procedure reproduces 96/96 stock historical raw rows (initial/A360/preB/B doses). Not hardware evidence.
- [Native-mode 1885 factorial](native-1885/): stock and projection B360 A4/B3; TDR support changes learned class from purple to orange but not aggregate. Writer reference drift .006748→5.19e-10 yet actual readout cue .837174→.836534 L2. 
- [Bank admission native](bank/native-1885/): all 216 actual writes to already registered old keys; no effective separation.
- [Historical consistent 1883 factorial](consistent-1883/): stock and projection A4/B4; TDR support A5/B4 (blue3/pink1, B heldout3/4); combo A5/B3. All events available; support qualified every declared application.
- [True target-step ablations](true-target-step/): 112 direct calls from identical verified pretarget states, 558 physical ticks, all16 exact stock replay/rollback, 32 actual TDR-zero calls. 
- [Fresh independent reverse order](fresh-reverse/): actual A7/8, old heldout orange eventful rank2 margin −.6714, strict gate failed before B; no retries/resampling, no fresh B efficacy claim.
- [Genuine bank admission / actual routes](bank-consistent/results/): old bank bytes exact but actual old heldout route changes, not repaired behavior.
- [Neutral-logit continuous cue](neutral/results/): no benefit, A6/B6 final all arms, worsens early acquisition and new heldout 3→2; no default.
- [True TDR-off complete native training/generation](tdr-off/results/): A5/B8, new heldout4/4, best total in this cycle.
- [Consistent 1885 TDR support replication](support-long/): final status in its report.

## Next high-value experiment
Do not globally disable TDR or hard-wire responses. Separate retrieval/proposal from the unit-strength TDR input cue. Keep actual native candidate retrieval and all Mesh decoder tokens, test query-supported TDR cue gain/conditional omission from identical pretarget states and then full train/free. Scale to active readout vocab exceeding TDR budget to distinguish shortlist effects from cue strength. For remaining old memory losses, compare source-only dynamic routing reliability (native CA3 pole provenance, confidence gap, nearest-bank domain competition) with matched bank separation and true eventful full-vocab outputs. No prompt-to-answer lookup, no fixed old-vector substitution, no heldout-derived calibration. Require independent fresh acquired old A, joint A8/B>=6 after B360, per-class and heldout and event-availability gates before claiming durable continual learning or using GPU. 

## Reproduction
Use an authorized checkout of ca3-fix with the exact runtime-source hash above, public GPT-2 assets in `$ASSETS/data/gpt2/{vocab.json,merges.txt}` and the CPU Python environment used here (Torch 2.14.1+cpu; one thread). Example for the consistent 1883 factorial:
```bash
cd "$REPO"
ROOT="$REPO/tools/probes/ca3_fix/results/hour-selective-memory"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$REPO:$ROOT"
"$PY" "$ROOT/linux_guard_2100.py" "$PY" "$ROOT/launch_selective.py" \
  "$OUT/credit.jsonl" "$ROOT/experiment_order.py" consistent_balanced \
  "$OUT/trace.jsonl" "$ROOT/driver_selective.py" \
  --assets "$ASSETS" --seed 1883 --panel short --order balanced_colors \
  > "$OUT/native.jsonl" 2> "$OUT/guard.log"
```
For native-mode omit the experiment_order.py command and its mode/trace arguments. For bank, neutral or tdr-off use the corresponding subdirectory's driver_selective.py and launch_selective.py, with parent result root on PYTHONPATH. For true target-step use launch_local.py and driver_tdr_true.py under the main result directory. Fresh reverse uses driver_fresh_reverse.py seed1891 long_fragment --reverse --arms control projection support. Fixed support-long uses seed1885 long_fragment --arms control support and 900-second guard. All runs declared in per-study preregistration files; logs compressed deterministically; verify SHA256SUMS at each result folder. Audits are read-only and preserve event-unavailable distinct from wrong. 

Coordination: Issue #44 comments 8159026667/8159105025 (Maximilator) independently report fresh Bnew W-only negative and binding-budget abstention; not duplicate. Their genuine CONTINUE-specific EOS contrast is complementary to our dynamic-read/TDR source intervention. Distinct cohorts, no claims of direct cross-experiment efficacy comparison.

## Completion and evidence accounting
All native jobs stopped by 18:40:39 UTC; the final support-long guard stopped at its 900-second wall bound during B360 free evaluation, after 10 partial rows. Total **1,680 group-restored free full-vocabulary checks / 15,204 physical evaluation ticks** across 105 restored panels; **11,520 completed physical training ticks / 2,181 genuine scored updates**, plus **112 independent same-pretarget direct calls / 558 physical ticks**. Ten incomplete free rows are not in validated panel counts. Repeated controls/known seeds are separate real trajectories, not independent samples. All source observations qualified under the native grounded-read reconstruction. Exact fresh reverse A7 gate abstention, no resample. No joint-gate pass; no GPU or main changes. The final support-long treatment produced A8/B0 at B120 and A8/B2 at B240 (same aggregate as stock); B360 partial does not qualify as replication. 
