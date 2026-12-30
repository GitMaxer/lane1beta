# P82 — P73 lexical lattice → P58 current occurrence → P64 pending native registration

## Why / exact scope

P73 proves immutable observed byte/token/Unicode/lexeme segmentation without replacing physical BPE IDs. P58 binds current `LiteralOccurrence`/selected BPE sites to an independently enrolled `Registry`, and actual isolated native `PilotScope`/readout Bank. P64 stages append+usage on a private native clone before explicit disposable commit. P82 joins those three isolated components with a minimal preflight, instead of promoting lexical similarity or re-encoding a partial BPE word into the native physical anchor. `sidecar.py` final P73 SHA256 `c577045d24c2c69dd841897fbbdb89be112f56c9e1061bce85b8e0af279a18b6`, P58 `registration.py` `8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41`, P64 `pending.py` `95d30efd1dda1a683ca0b8ce9907a825fac1ba6db904ea590684f33eeea6ecf0`, and actual common native source/app/encoder/pilot/reader/writer files hash-checked. No change to prior experiments, main, common/default runtime. No physical ticks/SLL/W/authenticated live owner/fact/occurrence acquisition. Independent event and role/class labels supplied by declared fixture, not inferred from source words; geometry not authority. Opaque native historical q and history seal carried in P73 source metadata, not re-authenticated by `LiteralOccurrence` (which has no q/byte-stream pin field), nor claim same historical physical anchor. Current P58 anchor independently computed from exact **whole observed support BPE IDs**, with actual native encoder, on disposable Bank.

## Bridge contract

1. Existing session's actual owner-bound `PilotScope.check(owner)` and Registry `current(receipt)` must pass **before** lexical support proof and again before stage/commit. Check exact P73 packet/scope and original raw bytes against `LiteralOccurrence.raw`/SHA. Source scope required, no sidecar permission. Independently enrolled current registry receipt still mandatory. P73 scope must be the same external event scope; archive record-local offsets alone cannot mint a native occurrence. Reject multiple current literal occurrences of the same role/class in the same scope/source/revision/raw, including distinct repeated positions; P58/P64 support one selected source per event here. Separate explicitly enrolled event scopes can represent same textual span without collision by geometry. Read-only inspection of pinned Registry's occurrence collection is fixture-specific; no generic runtime discovery or scale/performance claim.
2. **Existing P58 tokenizer proof assumes `presented = b' '+receipt.raw`, positions +1**. P73 supports full actual Flat strip+prefix, exact mode and presented-only sources. The bridge only admits verified `flat_prefix` mode with no original trimmed bytes, exact same original/source bytes. Original whitespace trimming outside that contract, raw/exact mode and absent original witness are BLOCKED; do not strip source receipt, shift metadata, retokenize or register a different source under inherited authority. To support other transforms later, extend independently witnessed original→physical mapping/registry protocol explicitly; no silent normalizing wrapper.
3. Original literal start/end from current receipt map to exact presented byte interval. Require whole grapheme boundary and complete typed lexical phrase (start/end exact lexical units, intermediate units lexical or whitespace). P73 currently treats hyphens/apostrophes/punctuation/symbols as separate typed units; unsupported actor-like compound spans/symbol labels deliberately refused, **not asserted semantically invalid**. Valid scalar boundary may split a grapheme (e.g. `cafe` in `cafe\u0301`), so scalar decode alone insufficient.
4. Exact byte slices for literal and whole selected support tokens are distinct. Compute ordered overlap pieces from P73 token/byte lattice, compare exactly to P58 `Tokenizer.prove(receipt, side.ids)` sites and IDs. Only ASCII whitespace may lie outside literal but inside support tokens, same as P58. Keep original actual support tokens even when word bytes start inside a BPE token; if literal endpoints not exactly BPE-aligned, P73 token-only export is refused. No independent physical token slice or replacement retokenized word. A complete lexical unit can still overlap unrelated punctuation: `s` in `John's book` is a whole P73 lexical unit but its BPE token `’s`/ASCII `'s` contains an apostrophe outside literal, and both P58 proof and new bridge refuse (explicit additional supplementary fixture after initial primary run). Role/fact/semantic truth not inferred by source spelling or soft feature.
5. Immutable Binding includes exact P58 Packet, P73 source pin, source interval, ordered token pieces/support sites, whitespace coverage, literal-only token slice iff exact, stream digest and registry epoch. Recompute/check against live fixture owner+registry before existing P64 private stage and before explicit commit/cancel. Pending stage and usage receipt remain P64's native result; tampered/stale packet/ticket refused. Injected failure rolls back committed bank/clears pending, stale pending discard changes private stage only. No fallback to unscoped write/read.

## Actual component parity

Two seeds 71/72, actual native BPE encoder; paired control P58+P64 and experimental P73→bridge→same P58+P64 run on separate isolated Banks with identical current Registry fixture. Source evidence includes exact archived CA3 role receipt (`218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`) and exact Wave21 history excerpt (`63351c1e7fab92a661f7e0241fd1d3bd66f64dbeda828a30bf0d7d84db00c213`), supplied original raw text and native BPE IDs match actual Flat native tokenizer. Six archived source cases/seed: CA3 `young architect`, `old engineer`, `pilot`, Wave21 `patient=Петър`, `agent=Mira`, `atlas`. Eight held source cases/seed: Cyrillic Ира/Лев, decomposed `café`, same-source repeated `Mira` first/last and distinct mixed-script `Мira`, Han 日本語 and Devanagari नमस्ते. They are fresh disposable component registrations with independently declared fixture event scopes, not old learned fact replay/14 new independent actual historical facts. No learner target or answer token. Native anchor formula and registration code exactly P58.

| Paired actual native component checks | Exact / total |
|---|---:|
| P58 Packet, actual selected source sites/order/count and projected anchor | 28/28 |
| P64 pending stage digest and exact usage delta | 28/28 |
| Pending stage unchanged committed bank | 28/28 |
| Explicit fixture commit bank digest, anchor, row and untouched older rows | 28/28 |
| New current scoped native read row/vector/score | 28/28 |
| Previously committed row + scoped read exact **between paired arms** | 182/182 |
| Previously committed score also equal initial earlier read | 169/182 |
| Same repeated literal, independently enrolled distinct event positions: identical selected IDs+anchor, different sites+rows | 2/2 |

12 archived-source registration cases and16 held-source cases across seeds. **24/28 (85.7%) literal intervals not exactly token-aligned**, all 24 have legitimate leading ASCII space overlap. Bridge uses exact P58 support IDs and literal byte slices, refuses standalone literal BPE token export. Four exactly aligned cases are Cyrillic/Petăr and Mira history spans under the two seeds. 13/182 earlier scoped scores change with accumulated committed usage **identically in both arms**; no claim old scalar scores are universally frozen. Older physical row bytes/digests and current scoped row/vector parity preserved. No new physical readout response semantics, no SLL/full-vocab evidence. Only staged native writer and scoped candidate reader component.

## Refusals / fail closed

Fixed primary 22 preflights plus 2 explicit supplementary punctuation overlap controls (24 total over seeds) refused with exact unchanged committed bank. 14/24 would pass **P58 byte tokenizer proof alone**, not necessarily P58 current authority check: split grapheme, unsupported compound/symbol policy, absent original witness, ambiguous repeated/different current same-scope literals, unenrolled occurrences. P58 proof appropriately rejects partial word with unrelated token bytes, exact/raw transform, Flat stripped-edge mismatch, alternate same-byte tokenization, and the explicit `John's` apostrophe overlap. This is a distinction between lexical representability, current source scope and existing token proof; not an accusation that full P58 would admit all 14. Literal constructor refuses 2 split-scalar UTF8 cases before registration. 12 tampered selected-site/scope/owner/proof attempts, 2 unauthorized commit, 2 wrong pending ticket, 2 injected post-field-assignment rollback, 2 cancel, 2 revoked pending commit, 2 stale discard preserve no-write/unchanged committed state. Example same source scope repeated `Mira Mira` with distinct position receipts: both Registry.current individually true, bridge declines ambiguous choice; independently enrolled separate scopes preserve distinct rows for repeated identical token support. No scope fabricated from raw equality.

Secondary **offline only** coverage audit (predeclared after primary parity) across full P73 source inventory. Construct hypothetical complete lexical boundary `LiteralOccurrence`, use actual observed BPE and compare exact P58 tokenizer proof with P73 overlap sites. No Registry enrollment, owner, fact authority or native writer, so counts represent source compatibility **not admitted registrations**:

| Dataset | Complete lexical units | P58 exact support representable | Representable but literal not BPE-aligned | Blocked existing transform |
|---|---:|---:|---:|---:|
| 1020 archived CA3 rows | 6912 | 6912 | 6912 | 0 |
| 156 Wave21 history rows | 468 | 468 | 432 | 0 |
| 60 held P73 exact/Flat views | 182 | 78 | 65 | 104 |

All 7,380 compatible archived complete lexical units have exact ordered P58 selected support; **7,344/7,380 are not literal-token-aligned**. All12 lexical units in six repeated actual Cyrillic history rows mechanically representable, not six new independent native events. Held transform coverage is deliberately incomplete: exact-mode views or actual Flat-raw trim change P58's expected complete stream, reject. No representable-case token support disagreements. A whole phrase including punctuation is outside conservative lexical phrase policy; coverage only complete one-lexeme units. Scope still externally required. Coverage counts are record positions, not independent samples.

## QA / integration disposition

Nine focused actual-component + pure lexical tests pass: whitespace-overlap support and no false BPE slice, complete lexeme with unrelated punctuation overlap, split grapheme/symbol, raw transform and no-original/alternate same-byte IDs, ambiguous same-scope repeated positions, site/scope/wrong-owner tampering, private pending authorization/cancel/injected rollback, stale revocation, separately enrolled identical literal support/different native row. Final actual qualification and comprehensive offline coverage both rerun byte-identical (raw coverage SHA256 `62a6d46a436705c996f6db2f1b0be696fd6fba5749dd89ae0b559cf3911dc4c3`). No runtime patch; no native physical train/eval. **GO as isolated cross-component compatibility gate for source-registration prototype, NO-GO for default installation.** Scientific value: we can distinguish immutable byte/lexical identity, exact physical token support, event authority and row allocation while preserving native anchor/usage parity. Remaining live boundary: carry actual authenticated occurrence/fact/row/epoch source proof, extend P58 raw-source transform to explicit original/physical map, evaluate registration-only old learned responses, lexical ambiguity/per-role acquired source and true downstream source→mix→event→physical read/full-vocab old+new/EOS. Do not equate P73 typed words or source scope with semantic roles or permission.

## Reproduction

Run from pinned checkout with prior P73/P58/P64 isolated experiment files available (their exact source hashes checked), native `pole_writer`, `pole_reader`, `pole_witness` helpers, official GPT2 BPE assets and CPU Torch/Numpy/regex. The P73 `run.py` helper reused only for offline source fixture loading; separate module name avoids conflicting `run` imports.

```bash
K="$PWD/experiments/knowledge_core_unification"
P="$K/purple_lexical_registration_bridge_v82"
A=reports/research/ca3_role_certificate_20261229/receipt.json.gz
B=/path/to/data/gpt2
H=/tmp/p82-wave21.json
git show 33ce941456a679526c2435e88930b16d17dcf97a:reports/research/overnight_four_directions_20261229/wave-21-role-lane/evidence_excerpt.json > "$H"
export PYTHONPATH="$PWD:$K/purple_multiresolution_lexical_v73:$K/purple_hdvsa_occurrence_registration_v58:$K/purple_hdvsa_pending_usage_v64:$K/pole_writer:$K/pole_reader:$K/pole_witness"
python "$P/run.py" "$A" "$H" "$B" --out /tmp/p82-qualification.json
cmp "$P/qualification.json" /tmp/p82-qualification.json
python "$P/coverage.py" "$A" "$H" "$B" --out /tmp/p82-coverage.json
gzip -dc "$P/coverage.json.gz" | cmp - /tmp/p82-coverage.json
(cd "$P" && P82_GPT2_ASSETS="$B" python -m unittest -v test_bridge.py)
(cd "$P" && sha256sum -c SHA256SUMS)
```
