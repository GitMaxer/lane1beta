# Round 14 — exact retained corpus lineage and artifact admission

Base `dc442fcebc97d23aa29ef7a722ead54165440213`. Actual public `compile_records`, `save_compiled`, `load_compiled`, `CompiledCorpus.verify_disjoint` and `TraceWindows` paths; synthetic graph fixtures, deterministic UTF-8 test codec only. No private data, external dataset fetch, native organism, checkpoint, GPU, official trainer or main/push.

## 1. P0 retained lineage split/shard integrity (E5 I5 C2 R1 = 16)

Original compiler unions family, scene, contrast, document, normalized scene/prompt, exact prompt IDs, complete native-role graph. Original `verify_disjoint` checked component/split overlap and duplicate normalized/token prompts, but trusted arbitrary component IDs. A self-consistent rehashed artifact can therefore reassign a retained member of the same family to another component (even another split or rank within a split) and pass load. This is inconsistent producer evidence, not a bypass of an independently trusted cryptographic signature.

The compiler and validator now share one observable exact lineage edge definition. Validator checks every retained exact edge maps to exactly one recorded component/split, including same-split component assignments; IDs must be canonical 64 lowercase hex. Exact token inputs are already globally unique. It does **not** reconstruct original component hashes or demand that all merged siblings remain in retained rows: a discarded exact duplicate may carry lineage; lexical near-dedup transitive edges are not independently replayed and semantic dedup is not claimed. Existing compiler assignment/record hashes unchanged.

Independent detached baseline accepted **12/12** fabricated components across family, scene, contrast, document, normalized scene text and complete graph (both train→dev and same train). Candidate rejects all, plus in-memory direct `verify_disjoint`. Probe records exact accepted/rejected family witnesses, including an independently passed test pin for the recomputed invalid artifact (content identity, not proof of semantic correctness).

## 2. P1 canonical artifact and supervision admission (E5 I4 C2 R1 = 14)

Concrete repros accepted by baseline:
- Unknown predicate-level JSON field was digested but silently discarded while constructing `Predicate`. Returned materialized record SHA **09705d44…** differed from verified artifact SHA **af19cd98…**. Candidate rejects unknown fields and rechecks complete materialized record digest.
- Duplicate JSON object key (last-wins ambiguity) preserved original effective digest but was not canonical serialized content; reject at parse of manifest and shards.
- Empty foil `()` bypassed ID validation because falsey; now check present even empty. Enforce canonical sorted unique acceptable-answer IDs, canonical query role name/status derived from observed spans, finite confidence and synthetic provenance, nonempty expected metadata. Native non-EOS ID admission preserved for prompt, canonical answer, alternatives, foil and all role spans.
- Manifest could independently misstate split counts, scored positions, role status, input count and provenance while raw records digest stayed unchanged. Retained summaries and input/duplicate arithmetic are checked, including strict integer count type rather than Python bool/int equality, retained provenance inclusion and feasible missing-source counts (discarded duplicates are allowed). Invalid summary is refused before creating a save destination. These checks do not verify rights, authenticate source truth or reconstruct the omitted input lineage.

## 3. P1 optional independent token/text alignment (E5 I3 C1 R1 = 13)

Even a correctly pinned artifact digest with syntactically valid token IDs does not establish that the strings map to those IDs. `load_compiled(..., encode=authenticated_codec)` optionally re-encodes retained prompt, canonical response and role span text using the same EOS-excluding contract as compiler. Separate witnesses changed each valid token ID while keeping the text and all digest checks self-consistent. The existing digest-only path accepts by design; supplied-codec recheck rejects. It is the caller's responsibility to authenticate codec assets against the pinned tokenizer SHA; this new optional check has **not** been wired to the official trainer and no production BPE assets were available for verification. A live tokenizer may have mutable caches; use standalone authenticated assets or an exact protected transaction, not unguarded live encoding.

V1 stores alternative/foil IDs but not their source strings: only range, nonemptiness and set relations are verifiable at load, not independent text→ID mapping. No fabricated recoverability claim. No new corpus format/version or canonical hash changes.

## 4. Canonical exact parity and overhead

Independent base/candidate compile of 17 rows (16 retained, one exact duplicate with distinct missing lineage/revision) gives byte-identical all four files and entire manifest. Train/dev/reserve records 8/4/4. Full window input/output/valid/loss masks exact; every answer token and EOS scored exactly once. Hashes:
- records `801123db082bbd2baa38311e3845ba9f357b654c99179411f5a1eae560a95289`
- input lineage `209020aadcf252a25cbf3a69b56857a6f6bc9085ff844145576556e6072f0e74`
- all window tensors `380a9fc62c286f8f7c41fd66c4fd030bfa8f3278b4f71a102a83df9d4afd3f43`
- manifest file `9331e0bcfb3e29a970bb9adfb094633f2db73ab54edaed2b1b5f730b0d48151c`

Additional synthetic 1,000-row smoke timing (3 repetitions, different processes, concurrent laboratory load, no paired performance claim), same compile records SHA `c7ddfbe0b265e6b285c7a3cbcd1db726c547518813ec204d01ab9e7c3333218c`. Base→candidate median compilation .399→.575s, saving .185→.343s, loading .232→.454s; RSS peak process ~46,172→46,692 KiB. This is a **validation cost, not speedup**. Additional lineage validation is O(N) and the extra materialized digest serializes each loaded record; released redundant compiler/loader indexes/JSON rows before constructing the new retained-lineage index. At large corpus scale profile and consider streaming exact structural materialization verification instead of a second full digest only after reproducing strict behavior. No 197k-row or G3 timing measured.

## Tests and scope

Actual paired probe `tools/probes/nightlab_round14_corpus_admission.py`; exact artifact evidence `round-14-corpus-evidence.json`. Initial dedicated 29 candidate passes; exact base 29 failures include **25 concrete DID NOT RAISE** baseline witnesses, three unsupported optional-codec checks and one positive test requiring the new optional argument (canonical legacy path independently passes exact paired control). Supplemental 37 existing corpus tests pass including legacy key roundtrip. Final suite expanded with save publication, strict count type and content-EOS controls. No official training workflow changes; review optional codec adoption separately.

Final clean candidate suite: **73/73** (36 dedicated, 37 original). Final probe exactly reproduces the stored candidate result. Evidence content SHA-256 `d71dbb0563ae7e3e876cc7641a279a403bbab1c8a4580c72258d83e007b81a5b`.
