# Wave 5 — exact native teacher-prefix acquisition

**Research-only diagnostic, not native caching or inference policy.** Baseline `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`; exact tested probe code `8eb4b3c0dba828ee81a46484d10770aa4b3e089c`. The historical NightLab R13 report measured 90→51 teacher-forced physical ticks and matching raw distributions. This rechecks the same distinct tiny actual protocol on current main, strengthens the comparison to complete exported runtime state before and after each distribution, and tests failed sharing controls. Production source, tracker, checkpoints and trainer remain untouched.

## Method

Three disposable 3×128 CPU Flat owners: seed19, seed73 and high-threshold silent19; native 32-token stand-in tokenizer, same controlled physical afferents as the R13 fixture, no forced spikes, no production model. Independent actual `teacher_forced_likelihood` is the authoritative reference. For prompt `What sensory signals?`, the three distinct registered content references are `neurons`, `neurons integrate`, `sensory signals`; each has exactly one EOS evaluation. Different future answers never enter the earlier distribution. The trie has five distinct prefix distributions (including the root and a mixed EOS/content node). The external traversal calls the actual native preparation once, then actual `_language_token_distribution` once per node with the same ordinary TF policy and exact prefix; every sibling fork starts from the complete local before-image at its parent. It compares each raw row against the independently measured oracle, including ordered IDs, raw logits and features, physical frames with native afferents/source/spikes, contiguous physical tick IDs, onset, eventfulness, query and pre/post full **exported runtime tree** digests (including RNG). Snapshot hashes are checked before and after sibling restore; no callback, external state or unexported cache coverage implied. This is diagnostic acquisition, not replayed inference, and the independent verification itself costs real ticks.

| Owner | Independent TF ticks | Shared actual TF ticks | Unique distributions | Independently observed free ticks | Independent / shared seconds |
|---|---:|---:|---:|---:|---:|
| 19 | 30 | 17 | 5 | 11 | 1.138 / .618 |
| 73 | 30 | 17 | 5 | 8 | .811 / .554 |
| silent19 | 30 | 17 | 5 | 5 | .757 / .777 |
| Total | **90** | **51** | **15** | **24** | |

All 15 unique distributions and their complete pre/post exported state digests match the independent oracle; all nine repeated shared observations match their own same-owner oracle rows; all outer raw anchors restore exactly. Silent19 never scores a distribution; a reused silent observation is not an acquired answer. Actual independent free seed19 emits [0,0,0] (budget), seed73 [8,31] (learned EOS, not accepted reference), silent19 [] (no event). No learning or semantic competence claim. Workload reduction is physical query acquisition **43.33%**, measured separately from time. Tiny silent arm is slower; no general wall-clock or GPU speedup claim.

## Negative controls and first-distribution boundary

Seed19 reversed traversal reproduces all rows and exact branch restores (17 extra physical ticks). Same-epoch different prompt rejected on the first actually executed distribution (5 ticks); changed TDR policy also rejected (5 ticks); injected sibling-boundary exception after restore aborts and restores the entire original anchor (11 ticks); one actual W mutation outside evaluation changes the source digest and is rejected before physical work (0 ticks), then the original source is restored. Duplicate complete paths and mismatched tree refusal are unit tested. All control work is charged: 38 ticks, plus 90 independent, 51 shared and 24 independent free = **203 total executed physical ticks**, peak process RSS 311.586 MiB, 7.307 s, one CPU thread.

**Important distinction:** the first genuine free distribution and root TF distribution on all three owners have identical measured raw frames, query, logits, feature, eventfulness, ordered vocabulary, onset and physical clocks, but **different complete pre/post exported runtime state digests**. Thus a physical observation alone is an insufficient complete-state key for cross-TF/free reuse. Do not copy a teacher snapshot into a live generation transaction, skip physical updates, share across changed owner/prompt/role/clock/weight/policy, or claim inference caching from identical first observations. This experiment never installs a cache and independently executes every free arm. Any future distinct owner-bound proposal needs exact transaction/continuation-state equivalence and new negative controls.

## Reproduction

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/tests"
python -m pytest -q tests/test_native_teacher_prefix_reuse.py
python -m tools.probes.native_teacher_prefix_reuse --out /tmp/teacher-prefix-reproduction.json
```

3/3 focused actual native tests passed in 8.04 s. Exact tested tool SHA256 `5b1c4294de776e85e31a91906e6e621c19c62cb00f7867c36292dcb978f65c3a`; full synthetic receipt `native_teacher_prefix_reuse_wave5.json.gz`, decompressed SHA256 `4ac7f71a4ad30c30b78331a2ed08d63ab848904148b5ff4a6778e6a047110694`. Receipt retains full small native logits and features, physical-frame SHA, exact clocks and pre/post runtime digest; full tensor owner snapshots not persisted. No GPU/G3, no production promotion and no private data.
