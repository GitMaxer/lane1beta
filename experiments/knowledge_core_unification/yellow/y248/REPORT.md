# Y248 · Exact prospective fixed-cue source correction

Wave16 current residual M, frozen Θ, synthetic independently generated source observations. Existing owner remains the only source of certified reads. A preview receives an explicit current event pin and independently supplied newer revision of the same source, role, group and exact cue. It never writes M, issues a certificate, or returns factual content. A source change invalidates this preview.

If cue x stays fixed, G stays fixed. For actual independently supplied changed target Δb, the exact finite delta is ΔR=G⁻¹A_SᵀΔB_S. Repeated composed paths use the full new matrix at every occurrence of the affected role, not an infinitesimal approximation. A change to the cue is explicitly refused here and needs a different geometry update.

## Actual verification
36 fresh panels (3 seeds × 256/512D × 32/128 sources per role × 1/8/16 revisions), rank8; 300 actual stock source revoke/acquire operations, each followed by fresh source-disjoint stock certification. All 36 new certificates passed; the unaffected role certificate object and Θ were unchanged 36/36. No preview after source mutation was accepted. Maximum map delta vs real refit 1.34e−15.
- 864 anticipated eight-hop paths. 858 had real admitted before+after reads; max predicted L2 shift difference 3.16e−15. Stock refusals before/after 6/3. Refused paths are preserved in the ledger and are not treated as observed outputs. The initial benchmark attempt exposed a stock support refusal; it was corrected only to record the refusals, not to change any data, gate or threshold.
- Among paired admitted paths, 531 improved relative to the independently generated oracle, 327 worsened. Mean panel L2 error .010966→.010594 (−3.39%). **Corrected source content does not guarantee every composed inference improves**; using this as an automatic retention policy is not justified.
- Strict newer revision, unchanged cue, altered plan and stale source guards tested. Two named tests passed.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y248.test_revision`; `python -m experiments.knowledge_core_unification.yellow.y248.benchmark /tmp/y248.json`. [Raw panels](results.json).
