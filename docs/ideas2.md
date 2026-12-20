Deep Comparison of Methods
Hybrid spiking substrates for native symbolic / mathematical reasoning
Evidence base: WisPaper deep search 723ca8fe-20b3-4be3-97b2-5906cb843c98 — status completed, 0 perfect / 89 partial matches, 1 round, 2023-01 to 2026-11. I read the full verification record (abstract, criterion assessments, quoted evidence) for 19 papers; the remaining ~70 identified by title are off-domain (power grids, legal alignment, higher education, ERP systems, manufacturing maintenance, clinical neurology, etc.) and are excluded. Every claim below is abstract/record-level, not full-text.

1. How to read the field: the method evolution is a chain of named bottlenecks
The single most useful comparative insight is that these are not competing alternatives. Each paper is a patch on the previous one's stated failure mode.

Stated bottleneck in the source	Remedy	Method
Membrane potential depends on full past spike history → spiking neurons are not parallel-scan friendly	PMBC boundary compression	SPikE-SSM (2024)
Deterministic Heaviside spike generation is sequential; scalar membrane potential is a limited hidden state	Stochastic SpikeSampler + tailored surrogate + SpikeMixer/ClampFuse	P-SpikeSSM (ICLR 2024)
Event-driven neuronal dynamics conflict with parallel computing	Light-weight surrogate dynamic network predicting after-reset membrane potential	SpikingSSMs (AAAI 2025)
Selective SSMs need dense, continuous gating → undeployable on neuromorphic hardware	SelectiveSpikingGate (LIF + synaptic EMA), low-rank readout (−60% params)	4SM (ICONS 2026)
First-order ODE neurons impose a "memoryless" bottleneck	Fractional-order SSM (f-SSM) long-memory kernels	LongSpike (2026)
Memory retention horizon is fixed, not spike-dependent	SA-HiPPO adapting retention to inter-spike intervals; NPLR O(N²)→O(Nr)	FLAMES (2025)
Temporal-only recurrence; no lateral or feedback interaction inside a timestep	Shared Neuron/Synapse layers + Multi-Transmission Loop for spatial recurrence	PHCSSM (2026)
Event cameras binned into frames → integration delay	Complex-valued C-SiLIF neuron driven by inter-event interval, per-event processing	REACT (2026)
Two important corollaries. First, six of the eight methods sit on the same SSM backbone and differ only in (a) how spikes are generated, (b) how the neuron state is represented, (c) how memory decay is parameterized. Second, none of them was designed for reasoning; their benchmarks are LRA, WikiText-103, psMNIST/sMNIST, Speech Commands, HAR-DVS, EvTTC. The reasoning question is imported from outside this cluster.

2. Master comparison table
Method	Venue / Year	Core mechanism	Spike / state scheme	Training route	Headline numbers	Local learning?
PHCSSM	arXiv 2026	Diagonal SSM core → shared Neuron Layer; inter-neuron communication → shared Synapse Layer; Multi-Transmission Loop iterates spatial recurrence within each temporal window	Adaptive LIF + synaptic delay + STP + Dale's Law E/I topology + STDP	Parallel-scan, plus RSNN mode converging asymptotically to it, no ANN→SNN conversion	Θ(D²) vs Θ(D²L) params; 1,312–4,891 trainables (1–4 orders below every baseline); x86, H100, Cortex-A76, Cortex-M4F; MCU run at 40 KB SRAM / 128 KB Flash	STDP listed as a prior (role in credit assignment unconfirmed)
URCHIN	BabyLM 2026	PHCSSM applied to language modeling; one horizontal layer, no attention	LIF + Dale's-law lateral connectome; activity recirculated to a fixed point per token	One weight set, two deployments (parallel SSM scan ↔ event-driven RSNN)	128 neurons, 4.23 M params; all 3 BabyLM tracks (Strict-100M, Strict-Small, Multilingual)	No
SpikingSSMs	AAAI 2025	Neuronal dynamics hierarchically integrated into the SSM block; sparse synaptic computation	Learnable thresholds; surrogate predicts after-reset membrane potential	Surrogate dynamic network → "orders of acceleration" vs iterative	LRA competitive with SOTA SSMs at ~90% average sparsity; WikiText-103 beats spiking LLMs with ~⅓ model size	No evidence
SPikE-SSM	arXiv 2024	Hierarchical integration of a concise neuron into the SSM block	Reset–refractory neuron; trainable thresholds and refractory magnitudes	PMBC enables parallel inference for spiking neurons	LRA + WikiText-103	No evidence
P-SpikeSSM	ICLR 2024	Probabilistic SSM neuron; inter-neuron communication via SpikeMixer, residual ClampFuse	Stochastic spike sampling (not Heaviside); surrogate tailored to stochasticity	Surrogate-function training	SOTA among SNN models on LRA, psMNIST, Speech Command; sparse firing	No evidence
4SM	ICONS 2026	Selectivity implemented as conditional state updates from sparse spiking activity; low-rank selective readout	LIF + synaptic exponential moving average inside SelectiveSpikingGate	Gradient-based (surrogate implied)	psMNIST, sMNIST, selective copying; LRA ListOps: surpasses S4 gold standard, significantly beats standard Transformers; −60% parameters	No evidence
LongSpike	arXiv 2026	Fractional-order state-space kernels with long memory, integrated hierarchically with neuronal dynamics	First-order-ODE replacement, fractional order	Parallel training formulation; code released	LRA, WikiText-103, Speech Commands; beats SOTA SNNs with sparse synaptic computation	No evidence
FLAMES	arXiv 2025	Structured SSM + event-driven computation; SA-HiPPO	Spike-interval-conditioned memory decay	NPLR decomposition	SOTA on LRA; HAR-DVS, Celex-HAR	No evidence
REACT	arXiv 2026	Fully spiking SSM, raw events processed one by one, no temporal binning	Complex-valued C-SiLIF, state driven by inter-event interval	Not stated in record	EvTTC 9.59% relative error @ 4.6 ms latency, within 0.15 pp of best learned method; 4 cm vehicle motion vs 1 m; INT8 quantization 18.5 → 2.8 mJ per 32,768 events	No evidence
Attention SNN	TPAMI 2023 (196 cit.)	Multi-dimensional attention over temporal, channel, spatial axes; weights modulate membrane potentials	Spiking response regulated by attention-weighted potential	Block dynamical isometry theory resolves spiking degradation / gradient vanishing	ImageNet-1K 75.92% (1-step) / 77.08% (4-step) Res-SNN-104; −0.95 / +0.21 pp vs Res-ANN-104; 31.8× / 7.4× energy efficiency	No evidence
Reconfigurable SNN cell	IEEE OJCS 2025	Mixed-signal cell with reconfigurable pulse width; auto-adapts rate and duration	Pulse-tuned LIF	n/a (silicon primitive)	45 nm, 27 μm², 1.86 μW; 99.12% N-MNIST, 96.37% MNIST, 78.64% N-Caltech101	No evidence
Abisko	IJHPCA 2023	Deep hardware/software codesign; memristor & ECRAM devices; chiplet	Device-level	n/a	Target application: HEP analog event detector	No
SNN math-models survey	Front. Comput. Neurosci. 2023 (29 cit.)	Benchmarks LIF/NLIF variants on identical inputs, counts spiking operations	Multiple	n/a	Efficiency/biological-plausibility trade-off quantified	No
SNN NAS survey	IEEE CIM 2026	HW/SW co-design survey of SNN architecture search	n/a	n/a	—	No
Distributed symbolic reasoning	Zenodo 2026	SNN activity patterns mapped to logical operations; distributed parallel processing	Event-driven spikes	Not specified	No evaluation reported	No
Logic-LM	EMNLP Findings 2023 (80 cit.)	LLM → symbolic formulation → deterministic solver + self-refinement	n/a	n/a	+39.2% vs standard prompting, +18.4% vs CoT; ProofWriter, PrOntoQA, FOLIO, LogicalDeduction, AR-LSAT	n/a (violates no-solver constraint)
GSM-Symbolic	ICLR 2024 (47 cit.)	Symbolic-template benchmark generator	n/a	n/a	Performance declines from numerical re-instantiation; up to 65% drop from one irrelevant clause	n/a (evaluation instrument)
ChaosBench-Logic	arXiv 2026	FOL ontology over 30 dynamical systems, 11 predicates, 621 questions, 7 reasoning categories	n/a	n/a	Frontier LLMs 91–94% per-item but 0% on compositional items; dialogue accuracy 53.1% (GPT-4 CoT) to 75.5% (LLaMA-3 zero-shot)	n/a (evaluation instrument)
Neural-symbolic KG survey	ACM TKDD 2024 (16 cit.)	Taxonomy: pure symbolic / pure neural / neural-symbolic for KG completion, complex query answering, rule learning	n/a	n/a	—	No
3. Head-to-head comparisons
3.1 SpikingSSMs vs SPikE-SSM — same lineage, opposite ends of one problem
Both integrate neuronal dynamics hierarchically into an SSM block and both use trainable thresholds; the author lists overlap (Wang, Guo, Lu, Zhang, Leng). The difference is where the speed comes from: SpikingSSMs attacks training (a surrogate network that predicts after-reset membrane potential, "orders of acceleration"); SPikE-SSM attacks inference (PMBC boundary compression so spiking neurons can be evaluated in parallel). They are complementary, not substitutes. If you need a frozen core that runs fast in deployment, PMBC is the more relevant of the two; if you need to train a large core at all, the surrogate network is.

3.2 P-SpikeSSM vs SpikingSSMs — probabilistic vs deterministic spike generation
P-SpikeSSM's diagnosis is that the deterministic Heaviside plus scalar membrane potential caps hidden-state capacity. Its answer is a stochastic sampler with a matched surrogate. SpikingSSMs keeps deterministic dynamics but adds an explicit predictive model of the post-reset potential. P-SpikeSSM additionally supplies a communication layer (SpikeMixer) — the only one of the group that explicitly addresses inter-neuron population mixing, which is the primitive you would need for binding across neuron groups.

3.3 4SM vs the rest — the only method with a compositional-reasoning result
4SM replaces dense continuous gating with event-driven spiking control and takes 60% off the parameter count via low-rank readout. Critically, it is the only paper in the entire 89-record set that reports a result on a task measuring composed operations: LRA ListOps, where it surpasses the S4 baseline and significantly outperforms standard Transformers. ListOps is nested algebraic composition, so this is the closest thing to symbolic-operation evidence anywhere in the SNN cluster. It is still benchmark-level, not a claim about variable binding.

3.4 LongSpike vs FLAMES — two ways to buy long memory
LongSpike changes the order of the dynamics (fractional calculus, long-memory kernels). FLAMES changes the adaptation of the memory basis (SA-HiPPO conditioned on inter-spike intervals) and controls cost via NPLR (O(N²)→O(Nr)). FLAMES is the more directly relevant of the two to your constraints, because a HiPPO-type basis is analytically derived rather than learned — the closest thing here to a genuinely frozen, invariant temporal basis.

3.5 PHCSSM / URCHIN vs everything else — the only spatial recurrence
All other SSM-family methods remain temporal-only: no lateral or feedback interaction within a timestep. PHCSSM's Multi-Transmission Loop recirculates activity to a fixed point within each temporal window, at Θ(D²) instead of Θ(D²L). This matters specifically for your program: variable binding is a within-timestep relational operation, and temporal-only recurrence cannot express it. PHCSSM is also the only method carrying Dale's-law E/I-asymmetric topology plus adaptive LIF plus STP, i.e. the only one with an endogenous stability story. URCHIN is its minimal language-model instantiation (128 neurons, 4.23 M params, no attention) and demonstrates the property you want most: one weight set, two execution modes, no conversion.

3.6 REACT vs the SSM family — the only phase-like state
REACT's C-SiLIF is complex-valued and evolves at the resolution of individual inter-event intervals. In a set where everything else carries a scalar or vector real membrane state, this is the only substrate that could host phasor-style representation (phase-of-firing, oscillatory binding). No paper in the set connects it to VSA or phase coding, but mechanistically it is the natural carrier.

3.7 Attention SNN vs the neuron-primitive paper — orthogonal layers
Attention SNN is an algorithmic efficiency/accuracy patch with a supporting theory (block dynamical isometry explains away spiking degradation and gradient vanishing), evidenced at ImageNet scale. The reconfigurable cell is a mixed-signal primitive (27 μm², 1.86 μW). Neither contributes to reasoning; both are candidates for a readout/regulation stage.

3.8 Native symbolic SNN vs LLM-plus-solver
The Zenodo paper claims SNN-executed symbolic logic with distributed parallelism, but the record shows no learning rule, no architecture separation, no evaluation — a claim without evidence. Logic-LM is the opposite: strong, replicated numbers (+39.2% / +18.4% across five datasets) obtained by an architecture your spec explicitly forbids (external deterministic solver). This pair marks the exact hole in the literature: rigor and constraint-compliance are currently on opposite sides.

4. Constraint scorecard
Scale: ✓ evidence in record · ~ partial/indirect · – not established · ✗ contradicts constraint.

Method	R1 no global BPTT (local plasticity)	R2 frozen structured core	R3 locally plastic binding layer	R4 non-trainable associative memory	R5 native symbolic/math reasoning	R6 homeostasis / E-I stability
PHCSSM	~ STDP listed, credit-assignment role unconfirmed	~ structured Θ(D²), but 1,312–4,891 params are trained	–	–	–	✓ adaptive LIF + Dale's Law E/I topology + STP
URCHIN	–	~ fixed topology, trained weights	–	–	–	~ Dale's-law lateral connectome
SpikingSSMs	– (surrogate gradient)	–	–	–	–	~ learnable thresholds
SPikE-SSM	–	–	–	–	–	~ thresholds + refractory magnitudes
P-SpikeSSM	–	–	–	–	–	–
4SM	–	~ low-rank readout cuts trainables 60%	–	–	~ ListOps composition (indirect)	–
LongSpike	–	–	–	–	–	–
FLAMES	–	~ HiPPO basis is analytically derived	–	–	–	–
REACT	–	–	–	–	–	–
Attention SNN	–	–	–	–	–	~ membrane-potential regulation
Reconfigurable cell	–	n/a (primitive)	–	–	–	~ adaptive rate/duration
Distributed symbolic reasoning	–	–	–	–	~ claimed, unevaluated	–
Read the columns, not the rows. R3 and R4 are empty across all 19 papers: no paper in this result set contains a locally plastic binding layer or a non-trainable associative memory module. R1 is thin: exactly one paper mentions a local rule (STDP), and it does not establish that STDP carries credit assignment rather than co-existing with gradient training. The tripartite architecture you specified has zero direct precedent in this search — it would have to be assembled, not adopted.

5. Gap analysis against the research objectives
Objective from the brief	Coverage in the 89 records	Verdict
Native symbolic/mathematical reasoning in SNNs	1 claim-only paper (Zenodo 2026); 1 indirect benchmark result (4SM on ListOps)	Essentially uncovered
VSA / HDC / RNS intersections	Zero papers, despite a dedicated query	Total gap
Phasor / oscillatory / gamma-theta binding	Zero explicitly; only REACT's complex-valued neuron as an enabling primitive	Total gap
Fixed/frozen spiking cores beyond random LSM	PHCSSM (structured Θ(D²)), FLAMES (HiPPO basis), 4SM (low-rank)	Partially covered, none literally frozen
Spiking SSM / Mamba-like frozen recurrences	Dense coverage: 8 distinct methods	Well covered
Homeostasis in hybrid plastic/frozen nets	Only PHCSSM's E/I asymmetry + adaptive LIF; Attention SNN's potential regulation	Thin
Spiking readout preserving temporal/phase info	Attention SNN (multi-dim attention), REACT (complex state), cell paper (pulse-width coding)	Partial
Working-memory attractors in SNNs	URCHIN's fixed-point recirculation is the only attractor-like mechanism	Thin
Local learning rules (STDP, e-prop, predictive coding, forward-forward, eq-prop)	STDP appears once as a prior; e-prop, forward-forward, predictive coding, equilibrium propagation: zero occurrences	Major gap, likely a search-recall failure
The four-zero rows are almost certainly a query artifact, not a literature fact: the search combined a very long prompt-style query with four short ones, and the record set drifted toward generic "SNN + SSM" and generic "neuro-symbolic" literature. A targeted re-run on e-prop, forward-forward, predictive coding spiking, modern Hopfield spiking, hyperdimensional computing spiking, and phasor neural network is warranted before concluding the field is empty.

6. Comparative verdict
Closest to your target substrate: PHCSSM. It is the only method that (i) makes recurrence spatial, so within-timestep relational binding is expressible; (ii) carries E/I topology and adaptive thresholds, i.e. an endogenous anti-runaway story; (iii) costs Θ(D²) with 1,312–4,891 trainable parameters; (iv) ships an RSNN execution mode that provably converges to the training mode without ANN→SNN conversion; (v) demonstrably deploys to a 40 KB SRAM / 128 KB Flash MCU. Its weakness against your spec is decisive though: the parameters are trained, STDP's role is unestablished, and there is no symbolic-reasoning evaluation at all.

Best supporting components, ranked by what they contribute:

FLAMES SA-HiPPO + NPLR — a principled route to a fixed memory basis with cost control, the strongest candidate for the frozen-core math.
4SM SelectiveSpikingGate + low-rank readout — sparse, deployable selectivity, and the only composition-task evidence (ListOps > S4).
SPikE-SSM PMBC — makes a frozen spiking core cheap to evaluate at inference.
SpikingSSMs surrogate predictor — the training accelerator you would need if any part of the core stays learnable.
REACT C-SiLIF — the only substrate that could carry phase/phasor representations for VSA-style binding.
P-SpikeSSM SpikeMixer — population mixing, the missing primitive for cross-group binding.
Attention SNN's dynamical-isometry argument — a theoretical license for deep spiking stacks; useful when you justify depth in a frozen-plus-plastic design.
Recommended assembly (my synthesis, not a source claim): frozen FLAMES/HiPPO-style temporal basis → PHCSSM-style spatial recurrence with fixed Dale's-law E/I topology → C-SiLIF-style complex state for phase-coded binding → SpikeMixer-style population mixing driving an STDP/three-factor plastic layer → fixed-point recirculation (URCHIN) as the working-memory holding mechanism → attention-style potential modulation at readout.

Evaluation instruments already in hand: GSM-Symbolic (systematic generalization under numerical re-instantiation; up to 65% drop from one irrelevant clause) and ChaosBench-Logic (30 systems, 11 predicates, 621 questions, 7 categories; frontier LLMs at 91–94% per-item but 0% compositional). Both are model-agnostic and would let you claim symbolic competence with real teeth rather than LRA accuracy.