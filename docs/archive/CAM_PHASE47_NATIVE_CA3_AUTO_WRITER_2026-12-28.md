# CAM XLVII — actual local CA3 associative writer: Hebb / Storkey / margin / logistic

**Статус:** explicit diagnostic, default off. Не G3.

## Механизм

Реальный native `ca3_store` использует фактическую bipolar writer activation \(\xi\) от native DG/CA3 physical step. Новая опциональная scope проверяет actual native input plan, ordinary reset, owner SHA, tick/sequence/assoc identity, фактическое изменение auto-associative матрицы и exact delta SHA. Native capacity shrink и clip оставлены те же, ни одного end-to-end gradient или хранения предыдущих patterns для обучения. При выключенной scope прежний native Hebb путь сохраняется.

Для симметричной \(W\), \(h=W\xi\), размерности N:
- native Hebb: \(\Delta W=\xi\xi^T/N\).
- Storkey local incremental: \(\Delta W=(\xi\xi^T-\xi h^T-h\xi^T+2W)/N\), diagonal zero, explicit symmetrization against rounding; exact scalar local-field oracle test.
- local margin: \(e_i=\xi_i\max(0,1-\xi_i h_i)\), \(\Delta W=(e\xi^T+\xi e^T)/(2N)\).
- local logistic surrogate: \(e_i=2\xi_i\sigma(-2\xi_i h_i)\), same symmetric delta. Не exact PID redundancy model, только task-local margin objective inspired by reliability.

Все четыре получают тот же actual native capacity decay перед local delta; diagonal remains zero. Sequence/assoc unaffected by these scoped writes.

## Фактический matched experiment

Fresh seeds131/137/139 × loads16/32/64/96, EC64, CA3 128, same synthetic random source inputs, 48 arms. 2496 real native physical learning ticks, 8640 real noisy/novel read ticks (embedded hippocampus, не full Life). Exact observed source writer codes и unrelated seq/assoc matrices между arms, independent FP32 weight reconstruction of each actual writer. Direct diagnostic: actual stored writer codes с 0/.1/.25 sign flips, native ca3_retrieve (no physical tick), отдельно от actual EC read с 0/.25/.5 noise. Raw baseline reconstructs actual current DG projection observed during same native read, не stored target. Target-code top1 via offline evaluation; no admission routing, no semantic claim.

| Load | Native direct / known | Storkey direct | Margin direct | Logistic direct | Native completed live | Storkey completed live | Margin | Logistic | Raw same-read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|16|11/144|138|136|129|10|49|33|19|53|
|32|12/288|76|60|61|11|36|16|18|102|
|64|14/576|94|63|58|9|33|16|17|201|
|96|14/864|87|50|43|9|23|10|10|291|
|All|51/1872|395|309|291|39|141|75|64|647|

Overall direct bit accuracy native .65294 → Storkey .67980; actual completed live bits .35079 → .46650 (margin .41307, logistic .40626). Raw same-read DG projection bit accuracy .70483, **raw still better than any recurrent alternative**. Storkey direct at low load16 gave .9767 bit recovery /138 of144 top1, but declines heavily with load and retains native capacity shrink; no claim published theoretical storage capacity reproduced. Novel high bit agreement (>=.9, descriptive, not actual admission): native completed0/288, Storkey3/288, margin/logistic0/288; raw5/288. No abstention guarantee without source gate.

**Measured mixed result:** Storkey improves direct and actual completed native cue versus current Hebb, yet completed path remains much worse than raw current cue. No promotion or default replacement. Follow-up focus: measure source-side reliability, source-conditioned recovery, and load/capacity interaction rather than declare theoretical generalization.

Source SHA ed08d95da919fb9c51f88b1918a3735346052f06592bcee399c89fb790338781. Raw [gzip](cam_phase47_native_ca3_auto_writer_2026-12-28.json.gz) SHA 7e0367a551f25359f53cdb0060995e1966df9fb6e6341ca87a54dfc97d4c9c53, independent [audit](cam_phase47_native_ca3_auto_writer_audit_2026-12-28.json) SHA c3b3ac42fcaaabd607b2fbc83bd70830c76e8b20e7a42206e0bc08907897fd6b. Audit recomputes same FP32 weights per write, actual physical/input sequence, perturbed source vector, all offline bit/identity metrics.

## Первичные источники

- [Storkey 1997: incremental local Hopfield learning rule](https://homepages.inf.ed.ac.uk/amos/publications/Storkey1997IncreasingtheCapacityoftheHopfieldNetworkwithoutSacrificingFunctionality.pdf) and [time-correlated patterns](https://www.research.ed.ac.uk/en/publications/hopfield-learning-rule-with-high-capacity-storage-of-time-correla/).
- [2026, Redundancy maximization as a principle of associative memory learning](https://www.nature.com/articles/s41467-026-78777-2): infomorphic local PID objective and higher capacity. Наш margin/logistic только local supervised stability residual, не перенос PID objective и не проверка заявленной capacity 1.59.
- [Adaptive Hopfield ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bdd5522a32b3a959a6d81fb6ddc1cb38-Abstract-Conference.html): context-dependent likelihood of variant, limitations of fixed similarity.
- [2026 CA3 prediction and CA1 adaptive gating](https://pubmed.ncbi.nlm.nih.gov/42421586/); [degraded CA3 pattern completion / DG separation](https://pubmed.ncbi.nlm.nih.gov/24462102/).

G3_tested=false; release_permitted=false.

Regression: CPU contracts + CAM 3317 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
