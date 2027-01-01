# Wave8 — Generation-bound incremental HKB proof transport

**Scientific question:** can a receiving stream retain the last verified compact proof snapshot, receive only the changes following local source correction/retraction, reconstruct the next full canonical proof, and verify it against complete actual current source evidence without confusing unchanged geometry with unchanged knowledge?

## Design / actual source boundary

- Actual Wave6 recursive `Session` source-complete graph/cue result and corrected Wave7 `hkb.proof_wire.v1` exact dictionary. Fresh independent tagged Atlas worlds, development 60001/60007, held 60103/60109/60119/60131, one width per world (256/512 alternating), 20 or64 roots held. Each world evolves sequentially, so the five transitions and repeated requests inside a world are correlated. No Wave5/6 cue policy or thresholds changed. Existing exact flat source comparator re-evaluates every current generation, including the complete alternative path set and all cue witnesses. Frozen held code manifest, no remote writes.
- Five actual sequential source changes through `KnowledgeBody.write` / revision CAS / `revoke`, fresh sealed `Memory.refresh`: (1) append two corroborating witnesses in unrelated remote scope/time, (2) revise one source witness preserving geometry and semantic event, (3) revise both independent witness groups of an actual `c` relation to correct its endpoint, (4) revoke one shared `b` witness, making unresolved competitors, (5) append fully corroborated new competing `a` root event leading to an unknown downstream identity. Source receipts/revision SHA in summary JSON. Endpoint correction is real source change, so identity switch after it may be correct; after revoke/competitor no evidence-free identity switch tolerated by exact reference. No arbitrary synthetic replacement of proof bytes in main panel.
- **Critical discovery in pre-held development and replicated in held:** root is already ambiguous, new competing graph source is omitted from paired-field geometry. The actual source epoch increases and recursive knowledge answer/path status changes, but HKB M content `generation` SHA **is identical**. Therefore the source boundary is trusted owner + source epoch + M digest + request, NEVER M SHA alone. Strictly increasing Atlas epoch required even with same M digest. Both base/new epoch, owner, generation, query hash, canonical old wire SHA and compact packet SHA explicitly pinned. Stable independently supplied `request_pin` includes exact ordered request objects and numeric query budgets (without source epoch); same request count/order, not stale request replay. `EPOCH_BOUNDARY.md` records correction before held lock.

## Delta representation

`hkb.proof_delta.v1` transparent canonical JSON with no authority flags set. Each of ten Wave7 typed tables processed in dependency order. For an old row, transform all child refs via old→new retained mapping; reuse only if the resulting fully structured row equals a row in the new canonical compact table exactly. If dependency removed/changed, no reuse. A literal new row otherwise. Integer base-row reference, string/array literal or unambiguous bounded `{"reuse":[first,count]}` for contiguous retained base rows when smaller than individual refs. No generic string substitution / quantization / gzip. Per-table sorted old removed indices required exactly; new rows distinguish introduced vs retained, old route and proof rows removal explicit. For ordered outcomes, reuse only identical request position with fully equivalent remapped paths, cue certificates and reasons; all other current outcome rows literal, explicit `affected_outcomes` list. Affected means proof/result descriptor changed, not necessarily proposal identity changed; route introduction/removal captures affected path structure. All complete/excluded/unresolved alternatives remain representable. Remap never from source result labels or hidden truth.

Receiver requires the exact locally stored prior `StoredBase`, obtained when prior generation passed complete trusted-source verification, treats it as history not current factual view. Delta encoder and reconstruction structurally validate both snapshots, canonical bounds, strict integer refs, exact base pin, monotonic epoch, no duplicate reuse, exact removed/affected manifests, no unauthorized request reorder, new complete digest and canonical deterministic re-encoding. Reconstruct **the exact new Wave7 compact bytes**, then `unpack` yields exact previous canonical DAG bytes. `verify_delta` independently chooses actual live trusted current owner/session/requests, confirms epoch+generation, and invokes Wave7 full exact source re-read (entire direct raw Atlas incidence directory/current source/cue/graph evidence), requiring exact canonical result equality. New source completeness mandatory even when every intern row appears unchanged. Old `StoredBase` and DeltaVerification frozen fields have `source_authority=False`, `execution_permitted=False`. Structural `apply_delta` output alone is untrusted. Sender self-hashes not authentication or fact permission. Failed/missing base, wrong request, stale/reordered/foreign generation, malformed/noncanonical/over-budget delta, incomplete current result fail closed; on missing baseline or budget refusal transport full snapshot/status, never partial graph proposal. Trusted receiver chooses base storage, not sender-provided claimed receipt; no multi-threaded atomic publication proof.

Default Wave7 limits retained (packet≤4MiB, old expanded≤16MiB, bounded typed table/paths/candidate/pin refs). Delta run expansion cap per table, explicit manifest recheck, exact final compact re-pack. Delta deliberately requires a complete current snapshot, not an arbitrary partial negative result. Epoch may skip due multiple witness revisions; exact pair of expected endpoints checked. For unrelated source events only high-level source metadata changes; no manufactured geometric change.

## Adversarial correctness

14/14 locked unit tests pass on real development source churn, plus one independent post-lock dev-only supplemental test. Five exact deterministic transitions and actual flat current parity, prior source epoch refuses after change even same M digest, missing base, wrong/reordered/replayed base, request reorder, foreign owner, explicit removed/affected manifest tampering, duplicate/huge/boolean run refs, malformed non-object/truncation/byte cap, forged compact/generation/authority headers. Strong adversarial cases: attacker lifts old candidate graph with omitted competitor into fully rehashed new current epoch/gen/request header; structural delta reconstruction succeeds but trusted complete new source re-read rejects mismatch. Ditto swap a genuine current pin into different candidate with all hashes recomputed, and supplemental completely fabricated new raw/claim SHA. These are explicit tests that a valid source-generation label or self-hash does NOT certify completeness. Actual receiver never grants source/factual/execution authority. No native Ziwago, GPU, learned weights, semantic language or natural EOS test.

## Held outcome — 20/20 exact source transitions, 4 independent worlds

Every source transition: new recursive result and current exact flat semantic + canonical compact bytes agree; source epoch/generation receipt correct; delta reconstructs exact new compact bytes and exact expanded canonical proof; trusted live verifier agrees with full snapshot. Reordered delta and old snapshot after source change refuse. 72/72/204/204 requests per world, 2,760 correlated request instances over five transitions; not 2,760 independent trials. All four held worlds independently reproduce key source-epoch phenomenon. No new retrieval accuracy claim: this transport preserves actual current source result rather than altering semantics.

| World / width / requests | Churn | Full compact B | Delta B | Saved | Affected outcomes |
|---|---|---:|---:|---:|---:|
|60103 /256/72|unrelated insert|92789|1910|97.94%|0|
|60103|evidence revision|92790|7223|92.22%|24|
|60103|endpoint correction|92783|6836|92.63%|20|
|60103|shared revoke|91159|19624|78.47%|62|
|60103|hidden competitor|91747|3247|96.46%|3|
|60109 /512/72|unrelated insert|92877|1910|97.94%|0|
|60109|evidence revision|92869|7269|92.17%|24|
|60109|endpoint correction|92849|6790|92.69%|20|
|60109|shared revoke|91265|19756|78.35%|62|
|60109|hidden competitor|91835|3217|96.50%|3|
|60119 /256/204|unrelated insert|221699|1917|99.14%|0|
|60119|evidence revision|221699|18019|91.87%|68|
|60119|endpoint correction|221660|17535|92.09%|64|
|60119|shared revoke|218994|44752|79.56%|172|
|60119|hidden competitor|219590|3291|98.50%|3|
|60131 /512/204|unrelated insert|221586|1917|99.13%|0|
|60131|evidence revision|221586|18068|91.85%|68|
|60131|endpoint correction|221519|17488|92.11%|64|
|60131|shared revoke|218828|44938|79.46%|172|
|60131|hidden competitor|219419|3304|98.49%|3|

**Aggregate post-base update traffic:** full compact snapshots 3,129,543 bytes, incremental transport 249,011 bytes, **92.04% reduction (12.57× smaller)**. Initial verified full base transfer excluded; a new peer requires it, and retaining old full snapshot costs memory. Local/unrelated updates 98.78% aggregate saving; evidence revision91.96%; actual endpoint correction92.26%; shared revoke79.19%; hidden competitor97.90%. All 20 deltas smaller, not a general guarantee for high churn. Transparent representative base, delta and exact next JSON from actual held same-M-digest hidden-competitor transition. Summary JSON includes actual source receipts, compact/input SHA pins and per-table introduces/removes/reuse counts for every run. No opaque archives.

### Knowledge/proof effects and independently identified changed paths

- Unrelated insertion: 0 outcomes affected, all 344 selected proposals preserved across worlds (initial 42+42+130+130). All pin/route descriptors reused (e.g. 620 pins/1045 routes at 64-root world). Only source metadata/counters/pins updated in envelope.
- Evidence-only revision: 184 affected outcomes, all 344 selected proposal identities preserved. Exactly one prior pin row removed and one replacement introduced per world (e.g. 619 retained /1 introduced /1 removed for 620-pin large base); 11/33 retained geometry route proofs replaced per small/large world because source proof edge changed, not because fact geometry changed. (Routes: 330/1012 retained +11/33 introduced/removed.)
- True endpoint relation correction: 168 affected outcomes; all 344 originally selected proposal identities happen to remain the same because corrected edge belongs to alternative paths in these cue selections. Current alternative route evidence changes, two old witness pins removed and two introduced/world; 10/32 old route descriptors replaced/world. Do not claim actual answer change on this correction; exact source and proof state changed.
- Shared revoke: 468 affected outcomes; 176 previously selected proposals withdrawn,168 retained, zero identity switches. Three proof pin descriptor rows removed per world (one actual witness revoked, others no longer represented in qualified current candidate/route evidence); 24/68 obsolete and14/36 new route descriptors per small/large world. This reflects deliberately conservative recursive incompleteness after shared-witness loss, not deletion of all other knowledge. No unsupported alternate selected.
- **New graph-only competitor, SAME M SHA**: all four worlds, actual owner source epoch +2 and unchanged geometric M generation hash, 3 affected outcomes/world, 2 previously selected proposals withdrawn/world (8 total) while 160 prior selections preserved. Two new live source pin rows introduced/world, old descriptor rows retained, one new route descriptor/world. A cache keyed solely by M digest would have silently retained eight unsupported prior proposals. Source epoch plus complete graph verification is necessary, even when pages and M hash unchanged.

## CPU and allocation tradeoff (held, medians across 20 independent-world transitions)

| Operation | Full compact | Delta operation |
|---|---:|---:|
|Encode ms|144.92|267.24|
|Strict decode/reconstruct ms|102.26|250.35|
|Complete trusted live verify ms|753.64|1046.14|
|Encode traced peak B|7,244,964|5,807,747|
|Decode traced peak B|5,798,735|8,847,672|

Delta sender first generates the full new compact snapshot; delta encode cost is **additional**, not a substitute for source query or full encoder. Delta decode validates base, reconstructs exact new compact, validates compact and canonical delta. Delta full live verify additionally recomputes complete current actual source; full snapshot verification same trusted recomputation. Times median of three encode/decode and two verification invocations per transition, noisy local CPU; 19/20 delta live verification slower (one noisy D512 revoke reversal), no speed guarantee. Largest measured delta encode584ms, strict delta decode398ms; live verify up to1.960 s vs full1.557s. Largest separately traced delta decode peak12.960MB vs full8.412MB. Tracemalloc only, excludes existing source/Memory and stored base residency; delta encode peak alone may be lower than full encoder but both performed sequentially, so no end-to-end RAM win. No compression dependency. This is a bandwidth/storage optimization when old verified base available, not CPU/RAM savings or source revalidation shortcut.

## Disposition / next integration

**Promising detached generation-bound transport for bandwidth constrained cross-stream updates. NO-GO as a replacement for full current source verification, native read path, or general CPU optimizer.** Use delta only if actual byte saving and exact cached base pin known, otherwise send full compact snapshot. On reconnect/missing base/chunk budget/epoch ambiguity send new complete snapshot; no stale proposal. For durable chains periodically checkpoint full snapshots rather than require unbounded delta history. Further CPU work may retain verified parsed base tables in local trusted cache, stream index remapping and strict canonical checks; on any actual source change independently recompute complete source semantics before accepting new candidate. Strong next scientific target: separate source graph epoch from geometric content digest in every cross-color cache/session, then prove conservative local incremental source completeness without rescanning all unrelated sources (authenticated current source directory updates and exact changed incidence proof), not simply trust old cached hits/pins. No runtime/default changes and no native claim.

## Reproduction

`sha256sum -c SHA256SUMS`, `sha256sum -c CODE_SHA256`. Exact source HKB dependency checkout `780ba8d40ecbd8cc87ebb6a2f614712b097b3a7a`; prior Wave6/7 experiment source hashes `DEPENDENCIES.sha256`. Include repository root and both prior experiment directories in PYTHONPATH. `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest -v test_proof_delta`; `python supplemental.py`; `python benchmark.py held` verifies preregistered code hashes and reproduces all 20 transitions plus representative transparent packets. `CODE_SHA256` manifest SHA `acfe0b49ab0f310c3da1eead04495698898b4f3d4cf82062040441425461dc8b`. `dev.json` development; `held.json` exact held source change details, per-table reuse and byte/hash/CPU/allocations, no raw archive.
