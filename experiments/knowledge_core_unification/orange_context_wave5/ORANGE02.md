# Orange-02 — reversible BPE grounding and exact native row-to-trace handoff

Branch multidimensional-orange, parent Orange-01
5438952a67325d0ea01102089a7fa05954f61fa6. Receiver shared multidimensional
29fd5f2e15e0d878d82ebf07e35997970cd75e85. No changes to native runtime,
main, shared branch, pretrained/master checkpoint, CI or default policies.

## What changed

Orange-01's literal-only qualification deliberately refused input whose
opaque identity did not equal the text span. This blocks independently
grounded aliases, including multibyte names. Orange-02 joins the existing
source_role_multiaxis Compiler (candidate only), pinned GPT-2 BPE source,
immutable current UKC source authority and the previous context-addressed
native CA3 component. The typed candidate uses giver, receiver, context
and requested role. It verifies all five actual fact and question spans,
including the repeated context and partner, then checks three explicit
input cues against independently registered current UKC receipts. The
address contains only observed role identities, not an inferred target,
response token, score, or raw string as identity. No special-case EOS,
answer routing, tokenizer bypass, or native weights changed.

- **Actual tokenization:** separate module instance of the exact repository
  tokenizer; same public vocab/merges SHA-256 verified before loading.
  Allow only canonical UTF-8 bytes (Flat.encode_text strips whitespace);
  prepend the same one space as native encode. Decode actual BPE tokens
  back to bytes, compare entire raw source, check every literal byte
  interval and trim *whitespace only* from each covered token span.
  A multi-token or split-UTF8 entity is not mistaken for a different
  identity. No semantic axis may use another axis's token interval.
  Independent direct call to actual Flat.encode_text verifies all native
  IDs for every admitted fixture. The token sequence becomes native
  source-only SDR input to both writer and cleanup (rather than Orange-01
  controlled byte IDs).
- **Independent input-source support:** exact Ground/Observed records from
  existing compiler, bounded immutable SID history, append new observation
  with unique SID, retract old observation and rebuild current compiler;
  contradictory grounding refuses, no old SID revival. Explicit cue
  expiry is a scoped raw-query/event revoke-only overlay. Chart is not a
  duplicate fact ledger or the source of UKC truth, groups are supplied,
  not externally authenticated. Original UKC must actually qualify the
  fact and the exact preregistered input cues. The compiler cannot mint a
  new role or answer grant. Corpus is shared for this fixture; conflicting
  aliases fail closed globally; scoped cross-domain grounding remains a
  future test.
- **No quiet re-pin:** input proof includes exact chart evidence,
  cue receipts, full BPE token pin and separate input-epoch. Both
  starting request and previously enrolled address require current proof;
  revocation also invalidates a prepared stage, even when the ordinary
  fact is unchanged. Current source fact retraction is independent and
  also refuses. A valid new wrapper is not sufficient to revive a
  revoked previous source row; explicit re-enrollment may append a new
  row, preserving history. Original default literal mode stays unchanged.
- **Native trace readback:** a distinct disposable actual
  DendriticPlateauMatrixReadout is populated explicitly by the test with
  exact detached bank bytes and marker-only traces, not a trained Flat.
  ReadbackLease verifies actual component bank, generation, export state,
  native apical threshold and current selected global row. It calls
  *original* ReadoutMath.resolve_episode_pole on the selected singleton
  solely to preserve the native threshold; it then reads that global
  row's genuine episode_trace/status. Unknown, changed bank, changed
  threshold, missing or ambiguous trace, expired lease or invalidated
  source do not return a trace. No q-only global fallback, no cache
  activation, no installation inside the active organism, and no
  output authority. The historical global q-only resolver is measured
  separately as the matched diagnostic; recover the correct row before
  attempting learning, not by using the marker trace to answer a question.

## Controlled actual native arithmetic result

The existing source-role compiler is fitted only on its original 64
annotated charts and independent grounding observations. Its existing
146 held-case inventory is used for the source-address trial with explicit
fixture cues. The 96 positive inputs form 16 source address groups × 6
distinct surfaces; the first of each group is the only memory enrollment
(16 total per component). The remaining five are **not used in writing**
(80 held read surfaces/component). They are not new linguistic supervision
without the supplied independent role annotations. All analog query vectors
are deliberately identical within each seed, so this is a source/trace
addressing stress test, not physical geometry discrimination.

Three fresh CPU readout components seeds 7201, 7207, 7211. Total 48 source
enrollments using actual _imprint_ca3_pole and 240 held native cleanups.
All 288 source reads match actual Flat.encode_text and current KnowledgeCore
addressed rows. Explicit marker trace registration uses artificial,
distinct row marker IDs only in a separate readback component, never
passed as target/teacher inputs to the writer, qualifier or read selection.
No native physical ticks or free sequence generation.

| Actual component / receipt | Result |
|---|---:|
| Native source enrollments and enroll reads | 48/48 |
| Held alias/wrapper reads, no memory writes | 240/240 |
| Full native BPE ID comparison | 288/288 |
| Exact literal span receipts | 1,440/1,440 |
| Of which multi-BPE / split UTF-8 | 1,404 / 576 |
| Negative input refusals | 150/150 (66 unknown, 48 negated, 36 conflict) |
| Correct selected global marker trace | 288/288 |
| Unscoped q-only global marker trace | 18/288 |
| Stale cue stage refusals | 3/3 |
| Revoked previous row refuses even with new valid wrapper | 3/3 |
| Other row reads retained after revocation | 45/45 |
| Actual originating and readback component export state unchanged | 3/3 pairs |

All input axes are observed in text and separate current registered cues;
no prediction of an unobserved answer role. The 96 surfaces are repeated
over 3 computational seeds, not 288 unique natural-language examples.
The apparent marker trace rescue is a direct consequence of correct row
handoff under identical analog vectors, not general syntax/semantics,
autonomous acquisition or learned EOS. The existing physical
context_transport/native_role_atlas experiments remain complementary:
source-address qualification does not itself separate physical readout
features.

## Reproduce

From checkout, CPU Torch (the experiment used installed CPU Torch 2.6.0)
and exact public GPT-2 vocab/merges:

```bash
export ORANGE_BPE_ASSETS=/path/to/gpt2
experiments/knowledge_core_unification/orange_context/run_bpe_checks.sh
# reproduce Orange-01 and unchanged historical components
experiments/knowledge_core_unification/orange_context/run_checks.sh
```

BPE_SOURCE_PINS.sha256 and SOURCE_PINS.sha256 verify the exact original
source code. BPE tests: 7 source/BPE lifecycle cases and 4 actual native
readback cases. Old selected regression suites: 13 orange context,
10 core, 7 writer/scope, 3 witness. 44 selected tests; not full repo CI.
Independent verifier reconstructs 146-case inventory, current compiler
candidate evidence, exact BPE spans and native token IDs, source proof
and address, source/marker trace/negative result counts from stored
BPE_RESULTS.json. Separate byte-for-byte repeat of the component protocol
does not reconstruct a learned organism.

## Orange-03 priority

Proceed on a disposable actual native Flat, not a blanket change to main.
Integrate verified writer/cleanup source spans with true training
`imprint_response_batch_vectorized` and actual observed episode-trace
registration, ensuring selected row is handed into _language_apical_context
rather than the q-only cache/resolve. Pin whole core/nonbank physiology,
trace/link generation, native source receipt, actual row, q and threshold;
explicitly disable or scope second hop and recent-pole alternatives where
necessary. First prove reversible A-only write/trace transaction and causal
selected row using actual training events. Then compare actual sources and
full-vocabulary free outputs across stock, literal, context+BPE address and
physical-context arm with matched sham, independent seeds, unknown
reversal controls, retained A after B and learned STOP. Do not select
from output labels or loosen source/physical gates. V675 margin diagnosis
is valuable only after real source/physical attribution, not an installed
external decoder. Coordinate selective integration in shared
multidimensional only after relevant gate passes.

### Evidence correction and repeat

The first independent verifier refused because the inherited authored fixture
SID is not globally unique across different wrapper variants. Actual source
addresses were unaffected, but a trace diagnostic keyed by that SID could
reuse a different surface from the same address. Corrected **both** the
benchmark's readback request mapping and verifier to bind each exact raw
input SHA-256, retaining the original SID merely as a fixture label. Reran
all source and native readback observations. The same 288/288, 18/288 and
150/150 totals were reproduced by the independent raw receipt verifier.
Final second component run produced byte-exact BPE_RESULTS.json:
`3f5debf782eddfb56b18d6a067156d892cb4438cb3e3239807420bbac7d304b8`.
Orange-01's existing previous raw RESULTS.json remained byte-identical:
`b038f3e21f304c37af188c1f05837f647a9590e3668ebc7fedc1a70330e1e0a9`.
