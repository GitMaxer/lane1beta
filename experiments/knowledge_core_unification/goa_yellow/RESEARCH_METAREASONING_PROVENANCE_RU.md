# Исследовательская связка GOA: ценность вычисления и минимальные носители доказательств

## 1. Resource-rational metareasoning

Primary sources:
- [Russell & Wefald, Principles of metareasoning, Artificial Intelligence (1991)](https://www.sciencedirect.com/science/article/pii/000437029190015C): computational action has value through its effect on the ultimate decision; uncertainty about computational outcome has to be represented.
- [Algorithm selection by rational metareasoning, NeurIPS (2014)](https://proceedings.neurips.cc/paper_files/paper/2014/hash/87b5e7e570f757a0b99f0a370ce2438c-Abstract.html): selecting the appropriate computation is itself a resource-bounded decision.
- [Learning to select computations, UAI (2018)](https://www.auai.org/uai2018/proceedings/papers/269.pdf): learned metalevel policy with features of the task, present belief and computation; approximate value of information.
- [Conservative Contextual Linear Bandits, NeurIPS (2017)](https://papers.nips.cc/paper_files/paper/2017/hash/bdc4626aa1d1df8e14d80d345b2a442d-Abstract.html): baseline performance constraints under probabilistic model assumptions.
- [Oracle-Efficient Pessimism, AISTATS (2024)](https://proceedings.mlr.press/v238/wang24a.html): pessimistic offline contextual policy optimization addresses distribution uncertainty.

GOA-compatible mathematical proposal (not a published theorem about this organism): state s=(explicit intent, current qualified evidence status, uncertainty, remaining hard logical cap, actual observed owner chemistry if independently qualified). Admissible actions A(s) are limited by the caller's epistemic objective, not freely interchangeable. Let Q be caller-defined task utility measured only from independently qualified outcomes in the same intent family. Candidate value:
\[
V(a\mid s)=\mathbb E[Q(s')-Q(s)\mid s,a]-\lambda(s)\,\mathbb E[C(a\mid s)].
\]
Cost includes feature extraction, authorization, implementation and independent replay/audit, not only search visits. Native capacity/page references, physical ticks and ATP are separate units; no unverified conversion. STOP when no positive conservative gain under remaining hard cap; missing/wrong evidence is not a cheap high score.

For a proposed learned switch from strongest static baseline b, measure paired actual \(\Delta Q\), \(\Delta C\) in independent owner/task groups, including refusal/cutoff and the cost of the learned feature probe. Only if a locked calibration gate has positive certified benefit and a separate untouched gate/held set preserves required quality and support should an optional route be considered. Statistical confidence is not a hard correctness certificate; each chosen semantic result still receives independent actual HKB verification. Default route remains strongest admitted static. No chemistry-to-reward claim without actual causal observations.

Evidence here: GY19 learned and recurrent policies failed strong one-shot controls, even a finite conditional order oracle after common probes. Same-call menu reuse reduces actual cost but does not erase the opportunity cost of repeated intermediate results. Where the caller explicitly requests intermediate stages, compare against the corresponding fixed same-call sequence, not a single final output. No need to fit a more complicated learner simply to satisfy an adoption target.

## 2. Source ancestry as a bounded diagnostic, not empirical causality

Primary sources:
- [Green, Karvounarakis, Tannen, Provenance Semirings, PODS (2007)](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf): semiring annotations for positive relational algebra and fixed-point Datalog, including richer (potentially infinite) recursive derivation provenance.
- [Bourgaux et al., Revisiting Semiring Provenance for Datalog (2022)](https://arxiv.org/abs/2202.10766): recursive provenance interpretations differ; the chosen semantics matters.
- [The Complexity of Why-Provenance for Datalog Queries (2023)](https://arxiv.org/abs/2303.12773): recursive why-provenance can be intractable even for limited recursion. Avoid a claim that arbitrary complete provenance is cheap.
- [Thapa & Staab, Causality and Minimal Supports in Recursive Datalog (2026, preprint)](https://arxiv.org/abs/2607.16443): inclusion-minimal endogenous supports viewed as a hypergraph for deletion-based explanation and robustness; not measured empirical causality.

GOA implementation target is narrower: current positive conditional proof paths with typed observed source groups and declared law fit/training assumptions. A footprint is a finite set of group names, not an independence probability. For monotone supported semantics, keep inclusion-minimal sets:
\[
A\oplus B=\min_{\subseteq}(A\cup B),\qquad
A\otimes B=\min_{\subseteq}\{a\cup b:a\in A,b\in B\}.
\]
This is a finite idempotent antichain representation for the selected diagnostic; it intentionally loses proof multiplicity and all supersets. Required head/guard/fit source groups and protected groups are explicit. A diagnostic minimal exclusion cut H must intersect each eligible minimal footprint F. Current HKB support/no-support is requalified independently under H and immediate proper subsets. Unknown, contradictory observations or stale fit are not negative evidence; no fact is deleted, no acquisition performed, no source independence certified.

For recursive positive grammars only, retain ranked grounded witnesses in a finite least fixed point and guard the target claim against tautological self-proof (diagnostic restriction, not a change to ordinary HKB observations). Candidate counterexample-guided dualization can avoid materializing an exponential collection of footprints: test a candidate set against an independently current support check, add actual surviving footprint only if verified, and repeat until all bounded minimal transversals independently qualify. A cutoff is incomplete, not proof of total absence. This is a strategy for selected regimes, not a promise of universal tractability.

## 3. Integration decisions

HKB Ultimate remains the single actual store; GOA does not store a second fact graph. Logical proofs/support/cuts and structural clique hypotheses have different semantics. Orange owns coordinates, Blue owns chemistry/plasticity, RACR must independently validate a current actual acquisition and role/dose contract. No combination of geometry, proof algebra or learned routing establishes the missing production Fact ↔ selected native Event association. Report independent positive and negative transfer, never promote results from synthetic HKB fixtures to physical learning.
