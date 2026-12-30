# Orange-06 — reconcile Orange with the shared stable CA3/fact-slot architecture

Shared work to integrate, not a second competing memory layout. Exact shared peer commit `7f2f63349d0a348148ecf42826e6daf2cab6f6e3` supplies `relation_panel/panel.py`, `relation_fact_proposal/proposal.py`, `relation_edge_index/edge_index.py`, and `fact_trace_bank/trace_bank.py`. These depend on exact historical `pole_reader/reader.py` and `native_pilot/role_source_panel.py` from `f8f70e2e9b00b5addeff2a4825ceecb50cb0393b`. SHA-256 pins in `shared_pins.py`; only these files are extracted by `prepare_shared_sources.sh`, no mutable branch resolution. No changes to `multidimensional`, `main`, native default paths, or peer code.

## Design correction

Orange-01–05 used an observed all-participant context address in its fixture (including Orange-05 both participant names occur in the input). That is legitimate when the full tuple is independently observed, but cannot become the CA3 row discriminator for a query-only missing-partner task. A stable identity + cue role is the anchor; observed context and operation locate current **fact slots** below that anchor. Participants explicitly missing from a query must never be reconstructed by source authority or placed into the row key/64D geometry. The peer implementation separates an opaque evidence permit from query-to-anchor arithmetic, independent fact annotations from actual native trace captures, and native fact traces from global row traces. Multiple contextual partners may make the global row trace ambiguous without conflicting with one another at the contextual fact slot.

## Source-layer compatibility, actually executed

The existing Orange `KnowledgeCore` + `AddressAuthority` with explicit visible-only `(cue,context)` axes is compared to the actual peer `FactSlotRegistry`, on exact independently declared raw fact/query spans. The Orange projection is used strictly as a fact-slot evidence qualifier, not a competing CA3 row bank. Both deal with actual positive witnesses from two distinct declared groups, reject conflicting/weak/unsupported facts, and never output the missing identity from the qualifier. Context and operation are independent typed source coordinates; role labels still come from supplied observation spans, not inferred natural language. Shared peer source-status gating is held common to both. Unsupported two-hop queries are refused rather than silently coerced to one-hop. Neither source group labels nor raw hashes are cryptographic guarantees of real-world source independence.

The teacher counterfactual swaps the two contextual maps, changing all 40 one-hop answers while leaving every visible query raw byte/BPE sequence, source declaration, stable key, and Orange visible fact-slot address unchanged. Both current fact proofs change; no target token sequence occurs in a qualified query. Orange's candidate index and full current ledger scan agree on all queries in both worlds. Shared permit currentness and explicit release are verified. No answer lookup is part of the authority output.

| Actual source compatibility check | Result |
|---|---:|
| Exact fixed source query inventory | 54 |
| Direct one-hop qualified by both | 40/40 |
| Exact disjoint observed source BPE span receipts on qualified queries | 80/80 |
| Unsupported/negative rejected by both | 14/14 (8 two-hop + 6 controls) |
| Teacher changes, visible slot/key remains unchanged, source evidence changes | 40/40 |
| Revocation invalidates previously issued permits | 2/2 |
| Revoked A loses the two-source requirement | both qualifiers reject |
| Same stable key, different context B requalifies | both qualify |

Fact-only A revocation does not imply a native synaptic erase, trace-bank deletion or physical recall success. The previous permits are both stale because the fact source epoch changed; a fresh unrelated B proof can still be issued, not a silent stale re-pin. Exact byte-identical repeated detached receipt SHA-256 `761fd2cf35eadfc1611ec0dfa8c8c71bedec9f9a58e828ba9f6f15ca81909dba` (`SHARED_SOURCE_COMPAT.json`). A small earlier reproduction command incorrectly attempted to find the two inherited components under the newer commit and failed; fixed to extract their actual historical pinned commit. The resulting exact module hashes match the peer component requirements.

## Native compatibility pilot

A separate small actual-Flat controlled context versus matched-angle sham pilot is the next qualification gate. This source-compatibility commit contains no native training run and claims no physical recall, native synaptic revision, or free-generation gain. The actual pilot, if qualified, will be published separately with raw receipts; do not activate the source-layer comparator in production.

## Reproduction

Fetch the two exact commits into the research clone before running the extraction script. Create an empty temp directory, run `prepare_shared_sources.sh "$tmp"`, put that directory first in PYTHONPATH after dependencies, then the Orange, source-role, UKC, pole writer/witness and native repository paths (as in Orange-04). Run `python shared_source_compat.py --assets PATH_TO_GPT2` and compare against `SHARED_SOURCE_COMPAT.json`. All BPE spans and peer source pins are qualified independently on every run. The two exact source commits are pinned, not fetched by the reproduction script. No release authorization arises from these results.

Verified follow-up: [Orange-07 — actual stable-row fact-trace pilot](ORANGE07.md).
