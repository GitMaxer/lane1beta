# Causal physical context-source factorial: 21/24 and state-dependent source interference

**Omitting both actual episodic and TDR vectors at the existing physical input mix, while retaining CA3, raises native exact free content+learned EOS from 18/24 to 21/24 on the exposed repeated panel.** All 18 previously correct responses retained, all 12 short correct, long responses 6/12→9/12. Each source alone yields 20/24. This is a fixed-mask read-only causal diagnostic, not a trained candidate or recommendation to remove memory globally. No mask rescues early304's remaining three long responses. Native all-on reference remains unchanged.

## Method and verification
Four exact native online-direction replay checkpoints 302/304×2/8, whole prior scalar receipts equal, all-on mask0 physical free/teacher outputs byte/score identical. Test every combination of three *actual resolved cue contributions* omitted at the existing normalized physical context mix (mask bit 1 episodic, 2 TDR, 4 CA3). The native source retrieval/provenance calculations remain executed; no upstream hippo_pool disabling, answer ID, synthetic teacher cue, altered W, logit rebias or auxiliary decoder. Each mask fixed before the whole trial and independent of requested answer, position, seed and history. Actual native physical forward and generation/teacher prefix run in read-only evaluation starting from the same checkpoint/RNG; guarded native rollback of entire observed state/owner/W/clock, and exact original training receipts. The only causal intervention is removing existing source components from physical input, with all downstream physical reafference allowed to evolve normally. A global effect is therefore evidence about the entire masked trajectory, not a local linear effect or a portable gate policy. Actual train references are only observed, never used to fit masks. All tensors transient, transparent scalar data only.

All 384 panels (192 free,192 teacher; 24 free and 24 teacher trials per mask, repeated same two exposed seeds and checkpoint/history combinations) with 672 physically eventful correct-prefix teacher position scores. All 84 teacher positions are eventful in every arm, no eventless free rows, and 1,926 exact disabled-source zero-norm/FP32 SHA checks. Existing 48 all-on panels included in native replay; 336 additional read-only masked panels, 5,620 extra physical simulation ticks, zero extra SLL. Native cached rollback one cache miss and 83 hits per isolated checkpoint (336 actual extra panel entries and same-state restore verified). Nine prior trajectory observer tests not counted again; eight new numerical/scalar tests pass. No missing or selectively discarded configurations.

## Full predeclared factorial results

|Omitted actual cues|Mask|302/2|302/8|304/2|304/8|Free total|Retained / new|Correct teacher /84|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|None|0|5|6|3|4|18/24|18 / 0|78|
|Episodic|1|5|6|3|6|20/24|18 / 2|80|
|TDR|2|5|6|3|6|20/24|18 / 2|80|
|Episodic + TDR|3|6|6|3|6|21/24|18 / 3|81|
|CA3|4|2|6|2|3|13/24|13 / 0|69|
|Episodic + CA3|5|3|6|2|3|14/24|14 / 0|73|
|TDR + CA3|6|2|5|3|4|14/24|14 / 0|69|
|All three|7|3|5|3|6|17/24|15 / 2|75|

Each entry is count of 6 exact free responses with learned EOS on that checkpoint (3 short,3 long). All scored teacher rows compare against entire 50,257 output vocabulary. Mask3 preserves all 12 short and gains three previously wrong long responses; mask7 loses three previously correct despite two gains. No one-size-fits-all source omission. Factorial average isolated omission contrast across other two bits (descriptive count difference, not a statistical estimate): episodic +1.75/24, TDR +1.75/24, CA3 −5.25/24. Pairwise average free interaction +.5 for each pair but individual states differ; e.g. 302 early combined ep/TDR is synergistic (+1 over both single masks), whereas 304 mature either alone reaches 6/6 and both together provide extra margin but no extra complete answer. Mean full-vocab teacher absolute margin over identical 84 physically eventful positions .778354 all-on, .781568 episodic off, 1.002205 TDR off, 1.007261 both off, .568978 CA3 off. Large terminal EOS scores contribute to aggregate mean; target-specific results below are more informative.

## The actual rescued and remaining first errors
All six prior first-failing free positions are verified against actual teacher correct-prefix score digest. Table uses true strongest full-vocab rival in each mask rather than a fixed losing rival.

|Seed,state,history: first error|All-on|Episodic off|TDR off|Both off|CA3 off|
|---|---:|---:|---:|---:|---:|
|302/2 h2 G|−.01283|−.00556|−.01394|+.00794|−.03974|
|304/2 h0 P|−.04060|−.04060|−.14810|−.14810|−.04060|
|304/2 h1 P|−.05898|−.05898|−.17184|−.17184|−.05898|
|304/2 h2 P|−.02737|−.02737|−.14509|−.14509|−.02737|
|304/8 h0 G|−.08055|+.03331|+.03460|+.21320|−.23654|
|304/8 h1 G|−.06421|+.05248|+.05651|+.23512|−.22796|

Every positive formerly-failing row above in mask3 yields a genuinely complete free sequence with learned EOS (302/2 h2 plus 304/8 h0,h1). At 304/8, CA3 baseline status `unique`, resonance .999366, actual episodic and TDR norms each ~1; removing either helps the same two long continuations, retaining CA3 boosts robust margin when both competing inputs removed. No claim that relevant memory is generally harmful. At 304/2 all three remaining P errors show actual CA3 trace `below_resonance_threshold`, resonance0 and episodic norm0, while TDR norm1; removing TDR *worsens* all three margins by ~.1075–.1177. No simple omission restores a cue that is absent. Next characterize actual CA3 owner/trace/threshold evidence and why the previously observed genuine training CA3 cue is not recruited; do not lower a threshold globally or fabricate a cue.

## Physical zone support and non-necessity of exact trajectory recreation
The previous nested physical audit showed differences in recorded afferent fields, including zeros for inactive zones. Match actual legal final-wave training forward to actual teacher read at same case/position/prefix and compare active membership only at time-aligned ticks (four ticks). At all five 304 transfer failures, common active-zone/time support is 4 slots out of union12 (Jaccard1/3); **conditional afferent cosine on those genuinely common slots is .98028–.98927**, far larger than .49 when inactive-zero slots were included. This supports routing/support mismatch over large continuous direction error within common processed zones. At 302 early G no common active slots, cannot estimate conditional cosine.

Crucially successful restoration does not require the exact training carrier path. All three rescued mask3 first-error rows become positive and complete despite measured training/retrieval active overlap unchanged (302/2 Jaccard0, mature304 Jaccard1/3). Mature304 empty-history G training vs retrieval winner-mass/grounded-field cosines remain0 even when free outcome is corrected; other rescued mature history remains ~.019 grounded field cosine. Actual input vector alignment may improve and actual readout becomes correct; different physical carrier trajectories can express the correct knowledge. Do not optimize exact population similarity as the sole objective. Need functional role-/owner-consistent context integration, preserve lawful sources and physical event contract, and learn to recognize source conflict/redundancy without erasing memory or relying on post-decoder heuristics. The observed gate is causal for the native physical trajectory under this checkpoint but not yet transferable or biologically optimized.

## Scope and next
Four exact native replays 3,180 physical simulation ticks/163 SLL plus 5,620 extra masked physical ticks = **8,800 actual simulation ticks, 163 SLL (prefix recreation only), eight focused tests**. 384 panels total, not independent samples. Cumulative position-independent research 134,052 ticks / 7,480 SLL; including historical Wave26 140,042 / 7,931. No runtime default, main/PR63, GPU, sealed305–308, or independent qualification. Old-control gate and all12 short pass on best uniform diagnostic mask, but 3 long failures and no new training candidate. Keep actual all-on learned state as reference; [next](NEXT.md) causal source reliability and CA3 trace retrieval without blanket suppression. [Plan](PLAN.md) · [reproduce](REPRODUCE.md) · [summary](summary.json) · [split raw receipts](raw_split/).
