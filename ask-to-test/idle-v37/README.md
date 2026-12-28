# Independent fresh native Deep V37 idle compaction replication
Pinned branch source `35602e8552232797deb49e5e745296b701dfec16`. Existing source test suite 2 passed (1.58s). Fresh predetermined seeds1009/1013/1019 (rather than branch977/983/991); exact branch source probe, actual local GenesisSynapse 8×8 matched runtime snapshots and subsequent native USNeuronPool sensory+signed teaching, existing advance_idle vs explicit unit interval. Ordinary, native floor-boundary and HetSyn, interval1/2/8/32/128 with/without plasticity. No whole-organism idle tick skip or source modification. 

Fresh 90 matched pairs, 3078 actual sequential local idle ticks vs90 native idle API calls, **450/450 measured scalar bounds pass**, 24/90 exact idle and post-teach owner, 90/90 matching subsequent actual spike tensors. Max drive difference2.026558e−6, max weight difference1.534820e−6, max eligibility difference2.622604e−6. Source branch reported same24/90 full exact, 90/90 next spikes equal on different seeds. This independently reproduces finite FP32 roundoff and scoped treatment, **66/90 full state not exact**; matching next spikes here doesn't imply future or threshold-near spike parity. No elapsed wall-speed or power comparison. Need targeted native comparator boundary witness and separately natural margin distribution.

[Raw fresh native receipts](fresh-native.jsonl.gz), [source summary](fresh-source-summary.json), [pytest](pytest.txt), [guarded actual probe output](fresh-native.txt). Reproduce on pinned source:
```bash
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -s tests/test_research_idle_roundoff.py
python tools/probes/deep_research_v_idle_roundoff.py --seeds 1009 1013 1019 --output-dir "$OUTPUT"
```
