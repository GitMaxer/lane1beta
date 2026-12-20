# SPEECH-022 rescore repair provenance

- Scope: laboratory-only post-run verification; no model, experiment, production source, checkpoint, membrane setting, learning rule, or data changed.
- Original source SHA-256: afa02c037460f3458d36ba0f6d1f4c5b4f7df40e3085d685975deba99b96938b (7982 bytes; recorded in the supplied manifest).
- Repaired source SHA-256: 04c05cfc30e7faa8f0272237a51edd0e4f44328287d0f12a60561326fdf08af9 (9331 bytes; updated in the lab manifest).
- Cause: runtime summary computes margin_min_mean_max[1] using float32 accumulation; independent reconstruction uses float64. Across all six probe outputs the only mismatching JSON paths were those mean fields. Maximum observed absolute difference was 2.384185791015625e-06; maximum relative difference was 1.151611681700151e-07.
- Repair: recursive strict structural/type comparison; math.isclose(rtol=2e-7, atol=1e-8) is permitted only at geometry/<position>/zones/<zone>/margin_min_mean_max/1. All other values remain exact; zero_control remains exact.
- Validation: 5/5 tolerance-contract checks passed; provided test022.py passed 5/5; all six probe files independently rescore as PASS. The four original probes were not rerun.
- Diff: rescore022.diff.txt. Prepatch source and manifest are preserved as rescore022.py.prepatch.txt and MANIFEST.json.prepatch.txt.

