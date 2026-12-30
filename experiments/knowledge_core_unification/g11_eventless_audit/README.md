# G11 historical availability vs content audit (Wave10)
Read-only independent replay of two completed G11 public-synthetic research receipts. No owner, trainer, runtime mutation or new policy. No data from seed4027 was read. Exact full receipts: 4013 SHA256 4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98; 4019 SHA256 1c662c13c7d0508c88ee6309fe25db5f9a35bb23e763f9bad44471112e2062a6. Both COMPLETE, same-owner and matched actual W-path gates true, release false. Source law reference: native ziwago/cortex/spiking_language.py SHA256 42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8, _final_zonal_source_mask uses final source >=0, not provisional winner. ziwago/organism/flat.py SHA256 65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30 _present_language_window uses bounded native recovery and final zonal event gate.

All 64 fixed post panels across two seeds, four arms, four train and four heldout per arm. Physical frame tensor raw hashes, type/shapes, clocks, actual active gates, spikes, final/winner labels, window availability, actual decoder presented vector and full-vocabulary score bytes validated; results contain counts, hashes, not raw prompt or response. A final source -2 is recurrent, -1 empty; positive final source can be valid even when recurrent residue dominates. No missing payload reconstructed.

| seed | arm | first initial 3-tick event | after recovery | exact with learned EOS | complete free ticks |
|---|---|---:|---:|---:|---:|
|4013|stock|8/8|8/8|6/8|72|
|4013|key only|8/8|8/8|6/8|72|
|4013|source cue|8/8|8/8|8/8|72|
|4013|common cue sham|8/8|8/8|6/8|72|
|4019|stock|0/8|6/8|4/8|88|
|4019|key only|8/8|8/8|6/8|72|
|4019|source cue|8/8|8/8|8/8|72|
|4019|common cue sham|0/8|8/8|6/8|96|

4019 stock green train/heldout both select unique CA3 rows4/2 (apical unique), actual prep t2 spikes 26/28 zone2. Onset t3–5 active zones [3,1], recovery t6–8 [0,2]. Across both full 6-tick onsets individually: zero cortical spikes, zero provisional zonal winners, zero final zonal cells, all1536 cells recurrent. Recurrent Mesh remained nonzero (initial max L2 1.0815/1.0968, recovery .5088/.5157). No available score/rank; sentinel argmax is not evidence that EOS or content won. Key-only green restores both with one zone3 spike at t5 (four final zonal cells each). Source cue green 84/106 spikes and134/152 final zonal cells in first window. Sham green restores only at t8 recovery, zone0 42/41 spikes,122/120 final zonal cells. Thus event availability is not uniquely attributable to source specificity. A scalar mass increase alone is insufficient to explain learned content.

Separate, across both seeds all 4 tan/red matched train/heldout pair comparisons in each stock/key-only/sham arm yield exact raw SHA aliases through selected q, actual presented input, read feature and full score. Scoped key-only/sham have distinct valid selected rows and unique apical status, but still identical native q; source-cue breaks all four pairs at all four stages, exact 8/8 in both seeds. No claim independent examples beyond two seeds and fixed role/literal panel.

Three native training waves each 240 ticks per arm. Eventless train positions appear in later waves in all arms, so read-only recovery does not prove learning policy. 4013 source has 3+5 eventless training positions, stock3+5; 4019 source2+3 vs stock3+6. The four arms are distinct acquired trajectories, even with exact matched path gates, not same-state read interventions. Raw caps, refractory thresholds, chemistry and full precodec source-mass not present; never infer causal cap or membrane mechanism from these trace rows. Eventless green is localized upstream of decoder availability, but its physiological cause is not identified.

## Prospective observation (no policy)
On one already-qualified acquired disposable owner, repeat stock and fixed source-key cue/sham at same owner pre-state, exact OFF repeat and restoration. Predeclare all existing source keys rather than select green. Join Wave8 precodec source receipt to actual post-codec input, same query/CA3 lease/resonance/apical, exact clock. At each actual prep and onset/recovery tick capture actual router weights/active zones and true threshold, per-cell basal/soma drive, pre-integration membrane, refractory/adaptation and chemistry before/after, actual spike, provisional Mesh winner, final zonal owner and decoder availability. Mark absent fields unassessed. Test three mutually exclusive gates: A no cortical spike; B cortical spike/proposal but no final zonal; C final zonal event but wrong content/EOS. Separately compare matched source content aliases in available C. Audit exact input/routed zone overlap and first event time relative to source prefill; no extra ticks to recover missing observations, no threshold change, no target-aware source selection. A better experiment must reproduce OFF, compare same-owner controls, report independent seed and heldout availability/quality/energy separately. Neither training nor live policy is proposed.

## Reproduce
With Python 3 and NumPy, one thread:
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python audit.py PATH_TO_EXACT_G11_V2_RECEIPTS > rerun.json`
Verify `cmp results.json rerun.json` and `python -m pytest -p no:cacheprovider -q test_audit.py`.
