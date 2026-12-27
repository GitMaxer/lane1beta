# Round 07 — exact language memory prefix identity and replay targets

Base `97aa3a3aab1ff2b5baf0ecd2a70e4e447c758b38`. PyTorch 2.6.0+cpu, one thread. **Rank E5 I3 C1 R1 = 13**. Concrete false memory support and target admission with malformed boundaries; ordinary correctly typed prefix and target semantics unchanged. No GPU/G3, logits, Coincidence decoder, rank costs, adaptation, trainer, physical rules, weights or main changes.

## Native reproduction

A real DualHippocampus stores episode ID17 and answer tokens [1,3]. Physical EC→DG/CA3, DHT store, then `dual.verify(ec)` return recalled ID17 (not a fabricated receipt). Native `language_evidence(...)` at prefix [1] gives vote {3:0.6833255181714559}. Baseline returns the same score and `supported` (zero mismatches) for [1.9], [True], [torch.tensor(True)], [torch.tensor([1])] and ['1']. Negative/out-of-bound IDs also receive partial recovery credit although they cannot represent actual stored token identity. The comparison used lossy `int()`. Exact nonmatching integer [2] is a legitimate different case and retains the established recovery law.

Actual `store_episode` also accepts token IDs torch.bool scalar True and one-element vector [1], permanently stores [1]. A malformed older payload can therefore gain positive voting and SWR teaching authority. Separately, valid scalar integer tensors in a legacy payload were used as dictionary keys by object identity, so repeated token3 produced two distinct keys and callers converting them to ints could overwrite the stronger score.

## Candidate

Use the shared Round06 `_exact_nonnegative_id` boundary for stored and recalled language tokens, retaining the existing signed int32 positive bound. Reject invalid prefix identities before comparison or evidence emission; do not confuse invalid data with real observed mistakes. Normalize valid scalar integer legacy vote keys by value after payload validation, retaining max score per token. Stored invalid payload rejected before any mutation; corrupt legacy payload abstains from language evidence and SWR language teaching. Independent cortical replay and native CA3 transitions are unchanged. No change to DHT address quantizer, actual learned weights, decoder, training objectives, or default learning rule. Ordered Python sequences and integer vectors of scalar IDs remain supported; scalar masks, float values, strings, negative and out-of-bound IDs do not acquire token identity.

## Tests and limits

- 15 focused tests: **14 baseline failures+1 ordinary control pass → candidate 15/15**. Actual DHT verify, native language vote path, storage admission, legacy corrupt payload, exact key deduplication, SWR callback, intended wrong-integer recovery.
- Targeted relevant dual/hippocampus/memory regression and chronology suite: **302 passed**, 0 failures (12.26s).
- Ordinary paired baseline/candidate records: **24/24 exact JSON equality** for FP32 and FP64 query, onset/continuation, wrong but valid prefix, end/excess prefix, integer vector prefix, previous-tick retention/expiry, three native SWR directions. Exact entire `export_runtime_tree(dual)` SHA before/after, raw votes/types and diagnostic/callback receipts; no tolerance. Evidence file includes shared records, adversarial before/after and unchanged offset observation. No full G3 or generation claim.
- Overhead is bounded extra O(prefix + compared target IDs) integer checks; Python int fast path, no new tensor arithmetic or GPU work on ordinary inputs. GPU scalar boundary reads have the existing inherent scalar synchronization cost. Not benchmarked.
- Legacy cortical-trace ID and DHT raw block-code mask coercions are still separate known admission issues, not silently included.

## Independent observation — window-local vs event-global prefix (not changed)

Real DHT recall for two stored windows, targets [1,3] and [5,7] with an explicit second-window receipt `window_offset=2,event_position=3`, recalls both IDs17/18. At empty prefix native Pool C nominates **1,3,5,7**; at prefix [1] it nominates 3 and 7 (the latter recovery). At full event-prefix [1,3] it nominates nothing because both window lengths are two. The literal receipt indicates later-window token5 precedes token7, not that it is event onset. Baseline/candidate agree exactly here. `tools/scalable_live.py` creates window-local targets and event offsets; Flat training builds a local prefix, while free response generation uses event-global sequence. Therefore changing the shared retrieval function globally to compare event position without passing the caller's coordinate frame would silently change training behavior. This should be investigated as an explicitly scoped interface (event identity, prefix origin, matched window, predecessor coverage); require native local-vs-global parity and no synthetic prefix reconstruction before promotion. It is not a new inference fix or causal diagnosis of G3 EOS behavior.

Reproduce focused tests with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_07_memory_prefix.py`. Evidence SHA covers compact sorted JSON of ordinary_shared_records.
