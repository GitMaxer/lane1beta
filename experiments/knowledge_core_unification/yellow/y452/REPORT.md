# Y452 — Byte-exact lexical BPE content selection, compound and numeric identity preservation

**Status:** detached general lexical preprocessing reference; no model/CA3 bank mutation, no new token IDs, no direct answer lookup/injection, no native efficacy claim. Designed for opt-in paired training/retrieval experiment, not query-only default change.

## Why

Y449 actual held-3/held-11 collapse occurs before cleanup: stock GPT2 BPE differs only in the short numeric suffix (IDs 18 and 1157), while `Flat.clause_content_ids` keeps decoded *pieces* length≥3 and drops `-`, `3`, `11`. Both resulting lists `[6358,15558,2723,2714]` are identical. A distinct source-aware first read trajectory therefore cannot be recovered by any downstream projector alone. The stock `ca3_sdr_address` fallback applies only if no complete BPE fragment survives; common words survive here. The proposed policy is not a special `held-*` rule: it groups complete lexical spans before filtering.

## Byte and identity contract

1. Start with actual, existing GPT2 token IDs and raw vocabulary byte alphabet. Reject unknown/noninteger/negative/special IDs. Decode each raw token into its **exact bytes** using the tokenizer byte decoder, concatenate the stream, and strictly decode UTF-8 once. Individual BPE pieces can legitimately split a Unicode code point; do not independently decode fragments with replacement characters. Invalid combined UTF-8, malformed alphabet, empty pieces, controls/format/private/unassigned symbols and orphan combining marks refuse. Canonical expected bytes may be independently supplied and compared exactly.
2. Segment joined text into complete Unicode lexical spans (`L/N/M`). Single internal connectors between lexical characters (`-`, `_`, Unicode dash, apostrophe, `.`, `/`, `:`, `@`, `+`) belong to the compound; comma joins only adjacent numeric characters. Prefix sign or decimal point before a number, and `@/#` before a lexical entity, are retained identity syntax. Outer punctuation, separators and whitespace are not content. This is a deterministic lexical heuristic, not semantic parsing or identifier recognition. No hardcoded source name/answer whitelist. No Unicode normalization: precomposed/decomposed text remain separate raw identities until a separate qualified semantic policy says otherwise.
3. For an ordinary complete word keep the old stopword/min-length policy (`len(word) >= 3` and `word.lower() not in CONTENT_STOP`); when retained, **every** original BPE piece of that word is kept, including shorter subwords. Numeric and compound spans retain all their original fragments even if length one or two. Ordinary short lexical units (including some languages' single-character words) still follow old policy; this limitation is deliberate here. No answer inference.
4. Exact byte offsets associate each indivisible original token with at most one lexical span; surrounding whitespace can attach to that token, but a token overlapping multiple lexical spans or lexical + external punctuation refuses rather than splitting/re-encoding it. Every input token and byte (including dropped punctuation/whitespace) remains in immutable reversible coverage. Output is an ordered subsequence of input IDs, with selected positions; no synthesized IDs/embeddings. Selected bytes must still form strict UTF-8. Output subsequence is not a reconstruction of omitted original text and may omit whitespace tokens; original_bytes/original_ids recover the exact full input.
5. Immutable `LexicalTokenizer` copies the full tokenizer vocabulary and byte alphabet, binds their SHA plus actual vocab and merges asset SHAs, and binds policy SHA including stopwords, special IDs, connector rules, Unicode database version, and version `yellow.ca3.lexical-spans.v1`. The expected tokenizer digest and expected raw canonical bytes can independently validate each call. There is no signature or native bank write authority. Low-level `plan_spans` assumes caller has pinned its tokenizer; use `LexicalTokenizer` for repeated native-side checks.

## Actual GPT2 evidence (token-only; zero physical ticks)

6/6 unittest PASS, actual repository GPT2 vocab/merges verified. `actual.json` contains exact token IDs, lexical/legacy subsequences, raw SHA and span membership for all test prompts. Source names generated independently of the algorithm; no calibration or answer labels.

| Fixture family | Distinct pairs | Legacy identical selected IDs | Lexical identical selected IDs |
|---|---:|---:|---:|
| Compound (ASCII/Unicode: hyphen, underscore, slash, colon, @, version, Cyrillic, CJK) | 10 | 10 | **0** |
| Numeric (signed, decimal, comma, date, time, hashtag) | 9 | 8 | **0** |
| Ordinary complete-word/punctuation controls | 5 | 5/5 exact old-policy outputs | 5/5 same old-policy outputs |

Actual held-3 selection: `[6358,15558,2723,2714,12,18]`; held-11: `[6358,15558,2723,2714,12,1157]`. Both are original ID subsequences; no direct token injection and no claim their eventual dense vectors are distinct. Exact byte/ID reversibility across all fixtures. Multi-byte `Жёлтый-2` split into actual individual GPT2 byte tokens reconstructs strictly and retains every original ID; precomposed/decomposed accented forms remain byte-distinct. Invalid UTF-8, special EOS, malformed IDs, wrong expected bytes, old tokenizer pin, orphan marks/format control, and synthetic indivisible token spanning `cat,` or `cat dog` all refuse. Immutable maps and deterministic repeated plans checked; policy or tokenizer mapping changes produce different SHA. This is structural address input distinction, **not** proof of CA3 pole distinction, SLL separability or native learning.

## Safe integration and version semantics

- Use one opt-in policy for **both** CA3 acquisition/imprint and lookup; call on actual canonical clause IDs. Existing `clause_content_ids` can be experimental adapter only; do not write default hook. The safe `contract.plan(actual_ids, expected_bytes=exact_canonical_utf8_with_tokenizer_leading_space, expected_tokenizer_sha=pin).selected_ids` validates the actual stream. If runtime uses a stripped/rewritten canonical clause, pass that exact stream, not original user-visible text guessed by adapter.
- CA3 keys, SDR indices, dense cue preparation, role/content schema and source receipts must carry `content_policy_sha` and tokenizer/vocab/merges SHA. Legacy keys remain in their exact legacy namespace/generation; never silently reinterpret an existing pole or slot as lexical-v1. Use a staged shadow bank or isolated experimental owner; snapshots/checkpoints without this metadata are legacy only. Reject incompatible mixed-generation source/lookup joins rather than converting keys by assumption.
- Reindex from **available authorized recorded acquisition material** (canonical text/actual original BPE IDs and current source receipts), not by attempting to reconstruct discarded fragments from old vectors. Recompute both addresses/SDRs and matching learned cues under the same policy; old physical weights cannot be asserted equivalent. Build new bank transactionally, verify cross-source distinction, same-source stability, existing old retrieval, full-vocab natural EOS and current source validity; explicitly report absent/revoked material and refuse unsafe migration. Keep exact old checkpoint/rollback path. Do not mix old and new pole evidence or permit falling back to an old ambiguous source as if unique under new policy.
- Measure actual matched native control vs lexical-v1 using fresh owners, old and new source prompts, same acquisition schedule and natural EOS, full vocab, exact CA3 raw+cleaned receipts and actual SLL row rank/difference, no target-aware route. A token-level distinct list may still collapse in dense VSA/CA3 or downstream Mesh. Gate SLL protected margins only after demonstrating genuine source-distinct read trajectories. Compare multiple compound/numeric families and ordinary old fixtures, not only held-*.
- Boundary cases: connector grammar can join e.g. domains/abbreviations and contractions; this is intentional lexical preservation, not a proof of semantic equivalence. Conservative ambiguous token/control refusal may defer some unusual valid text; do not silently fall back to lossy source addressing. Expand accepted grammar only through independently preregistered evidence and bump policy version.

Reproduce with repository root and actual assets:

```
PYTHONPATH=/path/to/lane1beta-beta Y452_ASSETS=/path/to/lane1beta-beta python -m unittest -v
PYTHONPATH=/path/to/lane1beta-beta python run.py --assets /path/to/lane1beta-beta --out actual.json
```

Files `lexical_spans.py`, `test_lexical_spans.py`, `run.py`, `actual.json`, this report. No native writes or branch changes performed here.
