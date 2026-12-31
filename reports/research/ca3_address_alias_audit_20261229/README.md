# CA3 address identity: native full-vocabulary and context-composition audit

**Disposition: structural address alias verified; no runtime change.** A continuation of the previous native validation roadmap, not a request to adopt a speculative tokenizer/typed graph or rewrite the architecture. This audit isolates the current language CA3 SDR channel, actual native BPE/VSA 64D geometry, and the zero-physical-tick query/CA3 pole-admission seam. No master, trained private checkpoint, external classifier, output mask, GPU, paid resource, or user computer.

## Exact source and scope

Executed source [4aa429014f4a06ddc96b5140081389e98d477b6b](https://github.com/GitMaxer/lane1beta/tree/4aa429014f4a06ddc96b5140081389e98d477b6b), runtime SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Current main when work began `7a30b5f6a17fd754ae465d53cf2972f32e7eccf7`; GitHub compare confirms no `ziwago/` runtime changes between the two commits, and exact relevant `readout_math.py`, `sdr.py`, `banks.py`, `readout.py`, `flat.py` Git blobs independently matched. The test checkout remained tracked-clean. Public GPT-2 BPE vocabulary/merges verified by SHA, 50,257 tokens, one fresh seed71 native encoder, Torch 2.16.0+cpu, NumPy 2.5.5, one thread. The two actual probes completed in 10.16 and 1.29 seconds (diagnostic wall, not performance benchmarks). The second fresh Flat is 4×256; no physical ticks or full Flat learning.

This is complementary to the existing Wave31 VSA fallback/pooled audit (not a forced-unresolved stress rerun), [Frontier 02.5 address admission](https://github.com/GitMaxer/lane1beta/tree/research/frontier-025-address-admission), [Frontier 02.6 adaptive consolidation](https://github.com/GitMaxer/lane1beta/tree/research/frontier-026-adaptive-consolidation), and CA3-fix A-only class discrimination. No duplicate long B training, source policy, or intervention in those branches.

## 1. Two different native SDR channels, opposite identity results

[Actual CA3 helper](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/parts/readout_math.py#L251-L264) sets three binary bits using three affine functions modulo 2048. For ID t and t+2048 all three bits are mathematically identical. The union over a list is also order-insensitive. This helper is **separate** from the compositional VSA encoder's 2048D binary SDR.

Call the actual native helper on every public BPE ID, compare exact active-bin tuple to independent integer formula, group by exact raw bit set. All 50,257 actual results agree. 2,048 distinct signatures; 943 equivalence classes of size 24, 1,105 of size 25. **591,768 distinct unordered pairs collide**; every token belongs to an alias class. The theoretical uniform isolated-hash-only top1 ceiling is 2,048/50,257 = 4.075%; this is a property of the code, not actual classifier accuracy, language quality, or a full CA3 upper bound. Example green (4077) and opponent (6125) share bits [272,782,2013].

Then use the actual [CompositionalVSABPEEncoder.encode_token_id and projection arithmetic](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/core/sdr.py#L747-L751), applying the same sorted nonzero gather and FP32 sum as `project_token_to_cortex`; compare exact native method output on a predetermined 60-token sample (all exact). Raw VSA active supports and raw 64D numerical/byte equality across the full declared BPE inventory:

| Actual channel | Unique exact codes /50,257 | Alias pairs |
|---|---:|---:|
| CA3 language SDR modulo helper | 2,048 | 591,768 |
| Compositional VSA raw sparse support | 50,257 | 0 |
| 64D native projection arithmetic, numeric equality | 50,257 | 0 |
| 64D projection raw byte equality | 50,257 | 0 |

Only EOS 50256 uses unresolved fallback, independently confirmed. Hence **do not claim a fundamental 64D exact collision for isolated tokens**, or that the modulo helper by itself causes native recall failure. This does not certify near distances or learned utterance identity. No broad VSA seed/checkpoint guarantee from one fresh encoder.

For all 591,768 modulo-alias pairs, measure actual normalized projection cosine via grouped native FP32 matrix multiplication. Deterministic matched control shifts the second token ID by one (wrap), so its modulo class differs; not independent samples or same-semantic comparisons. No semantic labels used for selecting isolated geometry.

| Cosine | Modulo-alias pairs | Shifted nonalias control pairs |
|---|---:|---:|
| median | .016965 | .017004 |
| 99th percentile | .315269 | .314687 |
| maximum | .599821 | .724094 |
| >= .985 | 0 | 0 |

No alias-pair cosine reached the actual writer's .985 merge threshold. Predetermined four colliding token pairs (4077/6125, 2266/4314, 4171/6219, 10912/12960), four nonalias shifted controls, plus separately labeled geometry-selected extreme two pairs (not independent prospective cases). Fresh actual `DendriticPlateauMatrixReadout`, actual `ReadoutBanks._imprint_ca3_pole`, actual `register_episode_trace`, and actual cleanup, with same and distinct synthetic response labels as separate controlled treatments. **20/20 component trials** created two distinct poles and each query resolved its own written pole with unique trace. These are isolated writer/cleanup calls with actual BPE codes, not native physical teaching or generated responses. The dense query channel can disambiguate modulo alias in this measured isolated-token scope.

## 2. The context-composition bottleneck is different and closer to the observed knowledge collision

Use actual stock fresh Flat `compute_stimulus_vec64` with normal theta-gamma temporal transmission; public BPE fixed shared prefix of 16 content IDs obtained from the declared controlled text, common to all arms. Vary only the prefix length in the fixed set {0,1,2,4,8,16}, then append one member of each of the four predetermined collision pairs or corresponding shifted nonalias control. This is a declared BPE composition stress, not natural paraphrase/role semantics. All 48 actual query pairs event-free (zero physical ticks, no Flat training); actual language CA3 source union from the corresponding token IDs. Pass each pair into a separate fresh actual CA3 component writer and cleanup with distinct controlled response IDs 4077 and 7872. Exact q vectors remain distinct throughout. Measure whether source SDR equal, actual q cosine, actual written pole count, trace identity and actual retrieval; distinguish resolving one's written pole from resolving distinct identities when both writes share a pole.

| Shared prefix length | Colliding-pair cosine min–max | Nonalias cosine min–max | Actual merged poles (each 4 pairs) alias / nonalias |
|---:|---:|---:|---:|
|0|-.03965–.06685|-.08973–.14016|0/4, 0/4|
|1|.42939–.73493|.41765–.73182|0/4, 0/4|
|2|.58716–.84609|.58219–.84160|0/4, 0/4|
|4|.74871–.91763|.74614–.91399|0/4, 0/4|
|8|.87216–.95608|.87761–.96294|0/4, 0/4|
|16|.95459–.98829|.95872–.98571|1/4, 1/4|

**Actual merge witnesses (both in the red family):**

- IDs 2266/4314 (red/floor), identical *source* SDR, q cosine .98829114, q L2 .15302823; written `[0,0]`, retrieved `[0,0]`, trace `unique→ambiguous`. Different controlled target IDs, same pole.
- IDs 2266/4315 (red/crowd), **different source SDR**, Jaccard .866667, q cosine .98571432, q L2 .16903099; written `[0,0]`, retrieved `[0,0]`, trace `unique→ambiguous`. Different controlled target IDs, same pole.

In the other 46/48 actual cases two separate poles and traces remained distinct. `both_resolve_own_written_pole` equals true even in merged cases because both writes belong to pole0, so that measure alone hides the failure. No exact q-byte alias in these 48. The actual [`_imprint_ca3_pole`](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/parts/banks.py#L13-L53) selects the existing pole if its dense similarity >= .985 and only afterwards merges its stored stimulus+response SDR evidence. A different input SDR does not prevent merging at that gate. The observed matched-context increase in q cosine is sufficient to explain both merges; do not identify the modulo collision alone as their cause. The writer received actual native q but its component call is deliberately controlled, not an actual supervised physical Flat wave. No native free-language outcome was measured. 

## 3. Decision and next gate

The structural periodic SDR helper is a real weakness, but this experiment **rejects the shortcut** that isolated token SDR alias automatically collapses CA3. Moreover simply making the SDR injective would not prevent the witnessed merge when source SDR is already distinct. The next prospective gate should distinguish source representation identity from semantic equivalence at write admission, testing true paraphrases and minimal contrast obligations on fixed, previously acquired native A cases. The candidate must preserve genuine semantic merging where warranted without collapsing different roles or attributes, and must separate source from response provenance (no target/answer lookup). Do not arbitrarily ban all near-similarity merges or change thresholds from this two-case controlled stress. Do not alter native learning, inference, or registration in this audit. Actual acquisition/retention/full BPE eventful EOS, same-owner rollback and independent seeds remain required before any proposed native activation. Conceptual architecture ideas from Lane's discussion have not been treated as instructions for implementation.

## Reproduction and integrity

`probe.py` actual full-scope source hash and VSA geometry audit + native component trials; `context_probe.py` actual native Flat composition / isolated CA3 admission stress; `test_probe.py` four focused controls and receipt consistency checks. Both measured exact actual outputs, no missing fallback data. The probe's full projection is the same native arithmetic on actually produced SDR; only the 60 predetermined direct method calls are independently paired — don't claim 50,257 duplicate calls to `project_token_to_cortex`. Data in the two JSON receipts include inputs, scopes, SHA and counts, not private weights. All 4/4 tests passed. Original data SHA256s verified:

- `receipt.json`: `3348415278fd6f7fac3b36a97988f666daa71bc93afddbd465bc7e3761926e7d`
- `context_receipt.json`: `163d2c5980feec81c0ea96ae556dc4dab89ae06487d32af00f3f396ba1912b05`
- `tests.log`: `7f0f33270c3f9ec7f84180725b0ca3e898030b6626c58f82b43d5a77dd61525a`

Run from a disposable clean pinned original source checkout with installed project dependencies and public assets at `$ASSETS/data/gpt2/`:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
P=/path/to/this/report
python -B "$P/probe.py" --source "$PWD" --assets "$ASSETS" --out /tmp/ca3-address-receipt.json
python -B "$P/context_probe.py" --source "$PWD" --assets "$ASSETS" --out /tmp/ca3-context-receipt.json
python -B "$P/test_probe.py"
```
The code asserts the exact tested source and public asset hashes; use clean disposable output paths. The actual current main runtime source was verified unchanged at task start, not silently substituting other source. On Windows follow AGENTS resource limits for heavy runs. No new full repository CI, GPU, language efficacy or default activation claim.
