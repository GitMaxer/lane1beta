# V.73: selective native current-owner positive vote audit

Research-only. Primary context: [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), NeurIPS 2017; [Learn then Test](https://arxiv.org/abs/2110.01052). We use a small deterministic audit grid, **not** a finite-sample confidence guarantee.

Actual native hippo-only training on four public-tokenized authored facts each in four fresh owner seeds. 16 actual training pairs, 128 whole physical training ticks; 48 independent actual empty-prefix query calls (240 whole physical query ticks). Native token3 theta schedule used explicitly as in V70. Actual native positive comparison receipt must have current DHT episode owner, zero prefix mismatch, and finite threshold/margin decision; no injected episode IDs, altered native votes or release. Two calibration seeds 1607,1609; independent reserve seeds 1613,1619. Read actual native comparisons only after native call. Fit 448 query/CA3/strength/margin combinations, requiring zero observed calibration wrong/novel accepts before optimizing coverage.

| Split / view | Native positive queries | Correct owner present | Shadow accepted correct / wrong / novel |
|---|---:|---:|---:|
| calibration exact (8) | 5 | 2 | 0 / 0 / 0 |
| calibration paraphrase (8) | 4 | 2 | 0 / 0 / 0 |
| calibration contradiction (8) | 4 | 0 | 0 / 0 / 0 |
| reserve exact (8) | 8 | 5 | 0 / 0 / 0 |
| reserve paraphrase (8) | 8 | 5 | 0 / 0 / 0 |
| reserve contradiction (8) | 8 | 0 | 0 / 0 / 0 |

Best admissible grid had **zero coverage**; abstain-all threshold query_min=1.1. Thus positive vote confidence or current owner status alone cannot ensure identity correctness; zero false claims here are vacuous, not useful risk control. All 8 reserve contradictions still produced native positive votes. Actual native raw query receipts and corresponding positive owner IDs retained. No promotion; improve order-sensitive native EC cue/current-content evidence and independent negative controls before selective admission. Never give PPR vote authority based on ranking only.

Reproduction: `python tools/probes/deep_research_v_public_vote_selective.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/public_vote_selective_v73`. Focused tests `tests/test_research_native_vote_audit.py` 2 passed.
