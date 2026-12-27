# Wave39 memory: discrete trace identity, actual CA3 information and graph mass

Baseline b61426432de6c59a54c5c2c787018db81c063d2b. CPU PyTorch 2.16.0, OMP/MKL threads 2. No G3, GPU, official trainer, checkpoint or native learning-rule/topology change.

## Concrete reproduced defects and narrow fixes

1. **Replay trace ownership.** Actual Hippocampus.store_episode accepted trace mapping 1→ones, "1"→nines, 2.7→fives, 3→"missing". It persisted column1 as nines, converted 2.7 into column2, and omitted column3. The cortical REM sprouting reader (organism_core / moe_cortex.sprout_rem_links) consumes these IDs as column identity, so admission must not fabricate or silently replace ownership. Allow exact integer and decimal-string IDs, reject negative/boolean/nonintegral/duplicate normalized IDs and invalid/nonfinite/empty trace tensors before append or DHT write. This is structural admission, not verification that a caller observed that column. The payload also admitted complex context and CA3 predictions by discarding imaginary components through float conversion. Require real dense tensors and finite FP32 materialization. Normal integer/string IDs and real FP32 payloads are unchanged.
2. **REM selection overflow.** Two actual stored episodes with Python finite errors 1e100 and 1e120 yielded [inf,inf] at the existing default-dtype tensor priority conversion. REM nevertheless aged both and modified weights. Preflight the same priority arithmetic and selection dtype before aging/mutation, including combined SWR→REM callback path. Preserve normal selection and priorities. This does not change accepted normal storage or promise rollback of arbitrary external callbacks.
3. **PPR transport overflow.** An actual three-node DHT with directed edges 0→1 and 0→2 each finite weight 1e308 produced ranked scores [.15,0,0] after one step, losing 85% of mass and selecting a zero-flow edge as a chain. Scale by maximum weight before summation only when the ordinary finite-weight row sum overflows. Result [.425,.425,.15] and rank [1,2,0], with the exact same mathematical ratios. Apply to both episode and concept graph. Ordinary row sum/order and expression are retained. The change is not a new PPR algorithm.
4. **CA3 information admission must match actual writer precision.** On BF16 two-batch population of all ones except one value 1+1/128, FP32 batch averaging yields two values [1,1.00390625], but actual BF16 averaging yields only 1. Old admission accepted it, actual bipolarization was all +1, and 4032 offdiagonal weights were written (n_stored=1). Even distinct BF16 vector values can round the mean threshold to the minimum and produce all +1. Conversely, an FP64 vector with one coordinate 1+1e-12 becomes constant under the old FP32 admission cast while its actual bipolar representation contains both signs. The admission now checks finite, genuinely two-sign population using the same actual dtype, batch averaging and threshold as the writer. Noninformative observations still break sequence adjacency; no change to valid Hebbian or STDP rules. This excludes degenerate writes, not a G3 occurrence claim.

## Validation

- New regressions: 17 cases. Initial broad memory/CA3/hippocampus/sleep/VSA gate (before final three CA3 cases): 491 passed, one skip, one known legacy test_memory_localization physical-rollback failure (independently reproduced unmodified baseline in Wave38, same outstanding-SLL-credit precondition). Final targeted CPU suite including CA3, prior memory regressions and integrated hippocampus: 125 passed.
- AST-installed original methods, same seed and actual public paths: 24 language stores exact full SHA; 3 combined sleep cycles exact full SHA and reports; 12 native PPR query reports exact including concept seed paths. Final CA3 change: 24 B2 actual Dual.tick iterations each in FP32 and CPU BF16 autocast matched full raw runtime SHA every step and exact arbiter/elapsed output.
- Cost: 8 measured paired repetitions after two warmup pairs, actual 512 stored rows × 12 REM preflight calls. Under heavy shared CPU contention, median 158.329 ms baseline vs 124.826 ms modified (~1.27×), but extra validation was added, not an algorithmic acceleration. Do not infer native/GPU speedup from this noisy result.

## Read-only experiment: finite-horizon PPR truncation error and ranking margin

Current native episode PPR discards propagation from p(u)<1e-6 each iteration. A fixed number of iterations is not a stationary solution, and a top-k ranking is not a semantic/causal certificate. New opt-in audit_dht_ppr_truncation in address_diagnostics accepts explicit live seed IDs (including repeated seed weights) and compares the same directed live graph with and without frontier cutoff; no state writes, native execution or global RNG.

For positive normalized (or substochastic) rows P, let unpruned iteration x'=teleport+alpha P^T x and pruned y'=teleport+alpha P^T(y-d), where d is the discarded nonnegative frontier mass. From the induced L1 norm of P^T <= 1, the exact-real finite-horizon error satisfies

    E[t+1] <= alpha * (E[t] + ||d[t]||_1),  E[0]=0.

The top-k membership margin of the pruned scores is sufficient when its gap exceeds E, because a reversal of any pair requires a combined coordinate error at least that gap. This does not certify internal top-k ordering or stationary convergence; implementation uses floating arithmetic (not interval arithmetic), reports the measured discrepancy and applies a 1e-12 margin slack. Zero scores for unvisited nodes are included in offline ranking; compare to the native reported TopK only when enough visited nodes exist.

Actual 128-episode fixture built through DHT.store_composite_episode with seeded 16-block codes and recurring concept IDs; explicit dominant directed link and weak edges, 15 iterations, alpha .85, cutoff1e-6:

| | Unpruned | Native-cutoff-model |
|---|---:|---:|
| Directed edge visits | 17,228 | 14,614 |
| Top5 | 1,0,81,113,65 | 1,0,81,113,65 |

15.17% fewer edge visits (not measured latency). Current actual native PPR on the same DHT and explicit seed returned exactly those five IDs. Final measured L1 diff 7.01733431595e-9, analytical recurrence bound 7.01733427045e-9 (difference ~4.55e-17 from floating arithmetic); pruned margin 3.03357045535e-4. The analytical margin condition holds on this fixture. Cannot infer the same from G3; need fixed captured graphs, actual seed traces, held-out verified recall and latency.

Potential research vector: local push/residual algorithms with measured error budgets rather than choosing a global threshold solely by trial. Preserve native order, identities, graph and no semantic claim until separate recall benchmarks. The directed weighted finite-step proof above is specific to our graph; do not directly apply undirected/unweighted complexity guarantees. Primary sources:
- Andersen, Chung & Lang, *Local Graph Partitioning using PageRank Vectors*, FOCS 2006, https://snap.stanford.edu/class/cs224w-readings/andersen06localgraph.pdf
- Andersen et al., *Local Partitioning for Directed Graphs Using PageRank*, Internet Mathematics, https://www.internetmathematicsjournal.com/article/1451-local-partitioning-for-directed-graphs-using-pagerank
- Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models*, 2024, https://arxiv.org/abs/2405.14831 (native project already cites it; retrieval inspiration, not proof of organism memory).

No claims of language generation, native learning improvement, or G3 validation.
