# M34 — exact prepared batch read для M32 generation
Base Wave16 6358798, Orange M33 5bf40b7.
Current detached banked read recomputes full owner+cue digests on each query and repeated point. Materialize immutable snapshot once under independently trusted owner and bank pins; compile exact anchor matrices, gate/margin/veto decisions, source proof terms (preserve ordered floating accumulation, especially OrthogonalOwner multi-term parent lineage). At each bounded batch verify plan seal and independently trusted CURRENT owner+cue pins. Unknown/malformed/stale behavior preserved; no approximate search. Snapshot is not a revocation channel: caller must supply trusted current generation, not a stale self-supplied receipt. Whole current generation reprepare after source revisions.
Motivation [exact/filtered vector indices](https://arxiv.org/abs/2507.11907), [autonomous HDC memory](https://arxiv.org/abs/2503.23608); not reproduction.

12 CPU panels: seed34101/256D,34111/512D × source-local/orthogonal owner ×24/96/192 independently bound artificial aliases with actual native BPE one-token numerical views, 1/4/8 banks. 128 query batch (single, repeated, 2/3/8 cue compositions +32 OOD). Direct per-query strict reference vs prepared batch five repetitions. **7680/7680 exact Prediction parity**, 1536/1536 stale generation refusals, 144/144 exact refreshed read. All panels admitted96/128; this is equivalence benchmark, not real semantic accuracy. Timings on selected CPU, warmed arrays:
|aliases|direct range s|batch median range s|speedup warm|including compile|snapshot JSON bytes|
|---|---:|---:|---:|---:|---:|
|24|1.368–1.806|.020–.023|67.1–78.5×|46.8–52.2×|128961–258337|
|96|3.924–4.725|.027–.035|134.7–143.9×|75.1–89.7×|423487–843559|
|192|7.242–8.473|.037–.044|189.5–203.4×|94.7–113.5×|815960–1623806|

Only detached batch read (not full organism or single-query read); major speedup removes redundant full SHA/JSON validation. Snapshot repeats provenance, especially orthogonal dependencies; next compact proof interning should reduce storage and revalidation cost without weakening source receipts.
2/2 focused unit tests exact owner/plan guard, stale/rehashed mutation refusal, malformed query, explicit collision veto parity. Benchmark_prepared_banked_read --assets --out, M34_PREPARED_READ_RESULTS.json.
