# Wave18 — witnessed literal acquisition and dependency-local M read

**Shared base:** Wave17 `71b25377522fa0ae8b27dd7034582876d52f50f7`.
Blue `3b61d9f52562` Wave19 learned lexicon, Yellow `a7c0a241686e` Y286 current HKB proof and Y376 cache-neutral BPE primitives. Orange M347/M349 provides the selective-dependency design principle, without importing a second graph owner into the shared core. Purple's observed-role/alias operators still need independently supplied source spans; its separate alias memory is deliberately not installed as a second factual owner here.

## Mechanism

`LexicalLease` derives Blue's bounded marker/value grammar from exact source-qualified HKB facts on the existing `ExperienceCore`. A training example is an independently supplied literal text plus exact native BPE IDs and a canonical directional HKB query. The current HKB event ID must be `text:<SHA256(exact UTF8 bytes)>`, the query provenance must match, the factual field must have the declared observed simplex poles/ordinal layout, at least two distinct corroborating source groups, and Yellow's exact reconstructed-field/source proof must agree with the factual lane. Source texts, addresses and groups are distinct across the fit cohort. Marker names and marker-to-axis associations are not supplied to the induction rule; the typed HKB facet schema and observed pole labels are external evidence. A copied input digest is not a trusted external witness by itself.

A successful grammar is an immutable derived candidate index. Its source pin binds the complete local dependency inventory, explicit facet schema, tokenizer pin and read layout. A global owner generation change requires revalidation of all fitting dependencies before the same derived grammar can be reused. It never silently refits on a changed source, replays a removed witness, or issues a fact based on a lexical confidence score. Unrelated HKB revision can preserve the exact grammar; a conflicting or revoked used source blocks it. This is safe reuse, not a measured asymptotic improvement (revalidation examines all original fitting dependencies).

Read requires an independently held model pin, owner generation and input receipt comprising exact text hash, BPE IDs and externally supplied 64D observation. The acquired categorical values become a hypothetical typed content cue in the existing `ExperienceCore.search` path. No candidate identity/target token is supplied to search, no generated candidate is fed into a factual query, no new journal/owner is created, and no authority/decoder update is granted. The tokenizer callbacks are trusted local code under an external asset pin. The process-local lease does not defend against arbitrary mutation of private Python state or certify the provenance of an arbitrary caller-supplied numeric view. Its external text-event convention and single context/role schema are explicit, not implicit natural language parsing.

## Results

Two fresh authored literal grammars/geometry seeds (12301 and 12307), each with 24 independently corroborated source-fit combinations and 27 held rearranged literal formulations. The three diagonal combinations are omitted from lexical fit in each cohort. All primitives remain witnessed in other contexts; this is compositional recombination of known exact literals, not unseen-word generalization. Every content target is independently present in HKB; it is not inferred as a new fact. The two widths are duplicate views of the same memory, not independent samples.

- Initial: 108/108 exact typed content candidates (54 independent queries; 12 width-view held lexical combinations absent from fit, six independent).
- Switch two externally witnessed content fields while preserving A chart, literal grammar, exact text/IDs/input receipt: 8/8 affected width-view candidates redirect to the other current address, 100/100 unrelated candidates preserved at both widths. Four affected and fifty protected independent queries.
- Return content to its original typed values using new external source revisions: 108/108 candidates restored. The exact owner journal does change, as expected.
- Add contradictory independent observation to one grammar dependency: 54/54 grammar reads refuse at 256D. Revoking the contradictory observation restores valid lookup on both cohorts without relearning. Revoking one original corroborating witness then refuses all 54/54 at 256D; direct witnessed content remains available.
- Eight malformed/unknown lexical controls refuse, eight invalid source/model/input/tokenizer pins are rejected. The separate regression checks exact integer ID types, vocabulary bounds and input receipt binding.

The actual run uses GPT-2 assets pinned in `wave18_lexical_lease_results.json`, the unchanged Wave17 tokenizer blob `daad7da10956431bb67695680883ee902718daed` and Y376 private memoization blob `384c2712551fc2e705fe7bacf092d646adf27b9c`. Native tokenizer *primitives*, not a live Flat owner, were initialized; the global memo cache remained empty/unchanged. All category labels and chart coordinates are synthetic external observations. **0 physical ticks**; no native learning, free speech, physiological or general semantic qualification; no throughput claim. The actual held result proves the end-to-end detached causal relation between acquired literal geometry and current shared knowledge under the stated source constraints.

Run from the integrated repo root:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.global_merge.test_lexical_lease
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.global_merge.wave18_lexical_lease --assets /path/to/assets --out /tmp/lexical_lease.json
```

The standalone regression uses an ASCII byte-like tokenizer fixture (no torch or GPT-2 assets), separate from the actual BPE experiment. Real next gate: external source and role/span witnesses acquired from actual organism input, not a fabricated text label; fixed input/Theta and revised M followed by equal-information native controls and paired free generation with learned EOS. The literal grammar cannot confer an independent source role or replace full native evidence.
