The strongest fit for your constraints is a **three-compartment spiking architecture**: a frozen, structured temporal core; a narrowly plastic VSA/phasor binding layer trained with local three-factor or predictive rules; and a non-trainable sparse associative memory for retrieval. This avoids global BPTT while giving the network explicit mechanisms for composition, variable binding, temporal persistence, and stable multi-step inference. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

## Executive summary

| Rank | Paradigm | Core mechanism | Why it fits |
|---|---|---|---|
| 1 | **Spiking phasor VSA / FHRR** | Spike phase encodes complex hypervector phases; binding is phase rotation | Native symbol binding, unbinding, role-filler composition, and algebraic operations without external solvers.  [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/) |
| 2 | **Frozen structured spiking SSM reservoir** | Diagonal S4/Mamba-like recurrence with fixed transition matrices and LIF/ALIF spike nonlinearity | Long-range temporal memory, bounded state dynamics, and a deterministic invariant core; can operate as an LSM with only readouts adapted.  [arxiv](https://arxiv.org/html/2506.06374) |
| 3 | **VSA-embedded attractor state machine** | Hypervector binding forms auto- and heteroassociative attractors that implement finite-state transitions | Symbolic state transitions and multi-step reasoning emerge from distributed attractor dynamics rather than learned global recurrent weights.  [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305) |
| 4 | **Local three-factor eligibility learning** | Synapse-local eligibility trace multiplied by a sparse neuromodulatory or target signal | Online rule acquisition without BPTT; compatible with e-prop-style traces, reward modulation, and direct feedback alignment.  [arxiv](https://arxiv.org/html/2509.13053) |
| 5 | **Spiking predictive coding / equilibrium propagation** | Local prediction errors and energy-based relaxation; optional two-phase EP | Locally computed errors support supervised or self-supervised adaptation, while preserving spike-based inference.  [arxiv](https://arxiv.org/html/2511.11320) |
| 6 | **Non-trainable modern Hopfield / sparse distributed memory** | Key-query similarity retrieval over stored hypervectors or spike patterns | Fast episodic retrieval decoupled from synaptic weights; suitable for facts, intermediate proof states, and rule exemplars.  [arxiv](https://arxiv.org/html/2404.02463) |
| 7 | **Homeostatic E/I-controlled hybrid** | Adaptive thresholds, synaptic scaling, short-term depression, and structured inhibition | Prevents runaway excitation and silence while retaining sparse, event-driven computation.  [arxiv](https://arxiv.org/html/2401.12559) |

## 1. Spiking phasor VSA

This is the most direct route to **native symbolic computation**. In Fourier Holographic Reduced Representations (FHRR), a symbol is a high-dimensional complex vector; binding is elementwise complex multiplication, which corresponds naturally to phase addition. Orchard and Jarvis encode each complex phase as a spike time within an oscillatory cycle, then use spiking phasor neurons and integrators to realize binding, unbinding, bundling, permutation, similarity, and cleanup. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

### Mathematical formulation

Let a role vector be \(r\), a filler vector be \(f\), and their bound composite be:

\[
z = r \otimes f
\]

In FHRR, with \(r_k = e^{i\theta_{r,k}}\) and \(f_k = e^{i\theta_{f,k}}\),

\[
z_k = e^{i(\theta_{r,k} + \theta_{f,k})}
\]

A spike emitted at phase \(\phi \in [0,2\pi)\) represents \(e^{i\phi}\). Binding therefore becomes **phase addition**, and unbinding becomes **phase subtraction**:

\[
r \oslash z = r \otimes z^{-1}
\]

Bundling is superposition of spike trains or complex phasors; cleanup is nearest-neighbour retrieval against a stored codebook. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

### Reasoning capability

This gives the system an explicit algebra for:

- **Variable binding:** bind a variable token to a value, e.g. \(x \otimes 7\).
- **Role-filler structures:** represent \(relation(subject, object)\) as \(relation \otimes subject \otimes object\).
- **Rule application:** store a transformation as a hypervector and apply it by binding.
- **Multi-step deduction:** maintain a working-state hypervector and repeatedly bind/unbind operators and retrieved facts.
- **Compositional generalization:** novel combinations can be represented because binding and bundling are compositional operations, not memorized input-output mappings. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

### Learning and plasticity

Keep the VSA algebra **frozen**. Use local plasticity only to learn:

- New atomic symbol encodings through sparse one-shot or few-shot storage.
- Associations between context hypervectors and rule hypervectors.
- Gating weights that decide which retrieved rule or memory is admitted into the active workspace.

A suitable rule is a gated three-factor form:

\[
\Delta w_{ij} = \eta\, m_i(t)\, e_{ij}(t)\, \left(s_j(t)s_i(t) - \lambda w_{ij}\right)
\]

where \(e_{ij}\) is a local eligibility trace, \(m_i\) is a sparse modulatory or attentional signal, and the decay term prevents unbounded potentiation. Three-factor SNN learning explicitly combines presynaptic activity, postsynaptic activity, and a modulatory third factor; it is designed to avoid runaway potentiation or depression through homeostatic constraints. [arxiv](https://arxiv.org/pdf/2605.15058.pdf)

### Key work

- Orchard & Jarvis, *Hyperdimensional Computing with Spiking-Phasor Neurons*, arXiv:2303.00066 (2023), later expanded in *Neural Computation* (2024). [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)
- Kleyko et al., VSA/HDC survey, especially the SNN-HDC intersection and phase-to-timing coding. [arxiv](https://arxiv.org/html/2112.15424v1)
- Cotteret et al., *Distributed Representations Enable Robust Multi-Timescale Symbolic Computation in Neuromorphic Hardware*, arXiv:2405.01305 (2024), which embeds finite-state machines in recurrent SNNs using VSA binding. [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305)
- HyperSpike, for HDC representations in SNNs. [web3.arxiv](https://web3.arxiv.org/pdf/2511.01838)

## 2. Frozen spiking state-space core

A frozen structured SSM is preferable to a random liquid-state machine when the core must preserve mathematical invariants, long-range dependencies, and stable temporal memory. Recent spiking SSM work connects LIF/ALIF dynamics to diagonal S4-style recurrences and Mamba-like selective state transitions. [arxiv](https://arxiv.org/html/2506.06374)

### Formulation

Use a frozen linear state recurrence:

\[
h_t = \bar A h_{t-1} + \bar B x_t
\]

\[
u_t = C h_t + D x_t
\]

\[
s_t = \Theta(u_t - \theta_t)
\]

where \(s_t\) is a binary spike, \(\Theta\) is the spiking nonlinearity, and \(\bar A,\bar B,\bar C\) are fixed. For stability, use a diagonal or block-diagonal \(\bar A\) whose spectral radius is strictly below one:

\[
|\lambda(\bar A)| < 1
\]

SiLIF demonstrates that heterogeneous timestep parameters and logarithmic reparameterization expand the usable dynamical regimes of spiking SSMs; SpikingSSM combines an S4D recurrence with LIF activation. [arxiv](https://arxiv.org/html/2506.06374)

### Spike encoding

Use a **hybrid temporal-rate code**:

- Input events are encoded as precisely timed spikes or burst patterns.
- The SSM state \(h_t\) retains a continuous exponentially decaying memory.
- Output spikes carry both onset timing and population identity.
- For symbolic inputs, first map tokens into FHRR hypervectors, then convert hypervector dimensions to sparse spike channels.

This avoids reducing all information to mean firing rate: the frozen core preserves phase, order, and temporal context in its state trajectory. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

### Why freeze it

A frozen core provides:

- **Invariant temporal basis functions:** different decay constants encode different time scales.
- **Deterministic composition:** the same input sequence always produces the same internal state trajectory.
- **No catastrophic forgetting:** the core does not change during rule acquisition.
- **Hardware efficiency:** only sparse spikes and compact states need to be maintained.

PHCSSM explicitly supports an LSM-like operating mode in which recurrent reservoir weights remain frozen and only the readout decoder adapts; it combines ALIF dynamics, short-term plasticity, Dale’s law, connectome-like topology, and reward-modulated STDP. [arxiv](https://arxiv.org/html/2604.01295v1)

### Key work

- SiLIF: *Structured State Space Model Dynamics and Parametrization for Spiking Neural Networks*, arXiv:2506.06374 (2025). [arxiv](https://arxiv.org/html/2506.06374)
- Shen et al., *SpikingSSMs: Learning Long Sequences with Sparse and Parallel Spiking State Space Models*, AAAI 2025. [arxiv](https://arxiv.org/html/2506.06374)
- PHCSSM, a spatiotemporal recurrent framework combining SSM dynamics with STDP and frozen-reservoir operation. [arxiv](https://arxiv.org/html/2604.01295v1)
- SpikySpace and SpikingMamba, showing the growing SSM-SNN interface. [arxiv](https://arxiv.org/html/2601.02411v2)

## 3. VSA attractor state machine

The most compelling bridge between spikes and systematic reasoning is to use **hypervector attractors as discrete reasoning states**. Cotteret et al. embed finite-state machines into recurrent SNNs by superimposing symmetric autoassociative matrices and asymmetric transition matrices generated through vector binding and outer products. [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305)

### Formulation

Let \(x_t\) be the current symbolic state hypervector. Define:

\[
W_{\text{auto}} = \sum_k x_k x_k^\top
\]

\[
W_{\text{trans}} = \sum_{(a,b)} (a \otimes c_{ab}) b^\top
\]

where \(c_{ab}\) is a context or operator vector. The recurrent update is:

\[
x_{t+1} = \phi(W_{\text{auto}}x_t + W_{\text{trans}}x_t + I_t)
\]

The autoassociative term stabilizes the current state; the asymmetric term moves the network to the next legal state when the appropriate operator or context is present. [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305)

### Spike implementation

Use sparse population codes:

- Each discrete reasoning state is represented by a high-dimensional sparse spike pattern.
- Attractor basins are formed by recurrent excitatory-inhibitory connectivity.
- A transition is triggered when an operator spike pattern arrives within a defined temporal window.
- Phase can distinguish simultaneous roles: for example, theta-phase for the current state and gamma-phase for the active operator.

This makes transitions explicit and robust rather than relying on a black-box learned recurrence. [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305)

### Reasoning capability

This architecture can implement:

- **Proof-state traversal:** axioms, lemmas, and goal states become attractors.
- **Rule-gated transitions:** a rule vector gates a transition only when its precondition matches.
- **Backtracking:** store prior states in the non-trainable memory and reinstate them as attractor initial conditions.
- **Systematic generalization:** new instances map to the same state-transition structure through VSA binding.

## 4. Local three-factor plasticity

For the plastic layer, use **eligibility traces plus sparse modulatory feedback**, not global BPTT. e-prop maintains a synapse-local trace of the recent contribution of pre- and postsynaptic activity, then applies an online learning signal; it avoids storing an unfolded computation graph. [arxiv](https://arxiv.org/html/2509.13053)

### Formulation

For a synapse from neuron \(j\) to neuron \(i\):

\[
e_{ij}(t) = \beta e_{ij}(t-1) + g(s_j(t))f_i(t)
\]

\[
\Delta w_{ij}(t) = \eta\, L_i(t)\, e_{ij}(t)
\]

Here \(g(s_j)\) is a low-pass-filtered presynaptic spike term, \(f_i\) is a postsynaptic eligibility factor, and \(L_i\) is a local or directly broadcast learning signal. Traces Propagation combines eligibility traces with layer-wise contrastive learning and is explicitly forward-only, memory-efficient, and fully local in both time and space. [arxiv](https://arxiv.org/html/2509.13053)

### Important distinction

e-prop is not literally a fully spatially local rule in every variant: its learning signal can depend on an output error and a fixed feedback projection. However, it avoids global BPTT and is substantially more hardware-compatible; fully local alternatives include ETLP, OSTTP, TESS, and Traces Propagation. [arxiv](https://arxiv.org/html/2509.13053)

### Best use in your architecture

Use this plasticity **only** for:

- Learning mappings from SSM reservoir states to VSA symbol hypotheses.
- Learning sparse bindings between task contexts and rule vectors.
- Learning readout associations from attractor states to actions or conclusions.
- Reward-gated consolidation of successful reasoning trajectories.

Do **not** use it to reshape the frozen SSM recurrence or the VSA algebra. That preserves stability and prevents the plastic subsystem from destroying the invariant computational substrate.

### Key work

- Bellec et al.’s e-prop line, as reviewed and benchmarked in recent SNN-learning surveys. [arxiv](https://arxiv.org/pdf/2605.15058.pdf)
- *Traces Propagation*, arXiv:2509.13053 (2025), for fully local forward-only learning. [arxiv](https://arxiv.org/html/2509.13053)
- *EchoSpike Predictive Plasticity*, arXiv:2405.13976 (2024), for online local learning in SNNs. [arxiv](https://arxiv.org/html/2405.13976)
- *Three-Factor Learning in Spiking Neural Networks*, arXiv:2504.05341 (2025), for neuromodulatory gating and homeostatic integration. [arxiv](https://arxiv.org/pdf/2504.05341.pdf)

## 5. Predictive coding and equilibrium propagation

Predictive coding is a strong alternative when the system must learn **structured prediction errors** rather than merely classify outputs. In spiking predictive coding, error neurons compute local mismatches between predictions and incoming activity; synaptic updates use local Hebbian products between error and presynaptic activity. [arxiv](https://arxiv.org/html/2409.05386v1)

### Formulation

For a layer \(l\):

\[
\hat x_l = W_l x_{l-1}
\]

\[
e_l = x_l - \hat x_l
\]

\[
\Delta W_l \propto e_l x_{l-1}^\top
\]

In a spiking version, \(x_{l-1}\) is a spike train or filtered spike trace, while \(e_l\) may be represented by the difference between excitatory prediction and inhibitory feedback populations. PC-SNN implements local Hebbian plasticity based on prediction error rather than BPTT. [arxiv](https://arxiv.org/pdf/2211.15386.pdf)

### Equilibrium propagation

Equilibrium propagation uses two relaxation phases:

1. **Free phase:** the network settles under input alone.
2. **Nudged phase:** output units are weakly clamped toward a target.
3. **Local update:** weight changes depend on the difference between the two equilibrium states.

A 2025 stochastic EP framework interprets noisy spiking dynamics through mean-field expectations, mapping stochastic spiking networks onto an energy-based Hopfield-like optimization landscape. [arxiv](https://arxiv.org/html/2511.11320)

### Best use

Use predictive coding for **online consistency checking**:

- Predict the next intermediate reasoning state.
- Compare it with the retrieved memory or the result of a VSA operation.
- Use local prediction error to strengthen or weaken the association between context, rule, and outcome.
- Use EP only when a slower, energy-based consolidation phase is acceptable.

### Key work

- *Predictive Coding with Spiking Neural Networks: A Survey*, arXiv:2409.05386 (2024). [arxiv](https://arxiv.org/html/2409.05386v1)
- PC-SNN: *Predictive Coding-based Local Hebbian Plasticity Learning in Spiking Neural Networks*. [arxiv](https://arxiv.org/pdf/2211.15386.pdf)
- *Stochastic Equilibrium Propagation for Spiking Convergent Networks*, arXiv:2511.11320 (2025). [arxiv](https://arxiv.org/html/2511.11320)
- *Towards the Training of Deeper Predictive Coding Neural Networks*, arXiv:2506.23800 (2025), for stable deep PC training. [arxiv](https://arxiv.org/html/2506.23800v3)

## 6. Forward-Forward plasticity

Forward-Forward is useful for **local contrastive learning of useful internal representations**, especially when labels or positive/negative examples are available. It performs two forward passes—one for positive and one for negative data—and updates each layer from a local goodness measure, with no backward error propagation. [arxiv](https://arxiv.org/html/2507.23643v2)

### Formulation

For layer \(l\), compute a local goodness score \(G_l\), commonly based on squared layer activity:

\[
G_l = \sum_i a_{l,i}^2
\]

Then update weights to increase \(G_l\) for positive samples and decrease it for negative samples:

\[
\Delta W_l \propto \nabla_{W_l}\left[\log\sigma(G_l^+ - G_l^-\right]
\]

In FFGAF-SNN, spiking activation layers can remain non-trainable black boxes while an encoding block adapts through FF learning. [arxiv](https://arxiv.org/html/2507.23643v2)

### Best use

Use FF for:

- Learning which reservoir features reliably indicate a valid inference step.
- Learning contrastive distinctions between correct and incorrect rule applications.
- Training sparse encoders without differentiating through spike thresholds.

It should not be the primary mechanism for sequential credit assignment, because it is less naturally temporal than eligibility-trace methods. But it is excellent for shaping the **plastic binding/readout layer**.

### Key work

- *Backpropagation-free Spiking Neural Networks with the Forward-Forward Algorithm*, arXiv:2502.20411 (2025). [arxiv](https://arxiv.org/html/2502.20411)
- FFGAF-SNN, arXiv:2507.23643 (2025), which treats spiking activations as black-box modules. [arxiv](https://arxiv.org/html/2507.23643v2)

## 7. Non-trainable associative retrieval

The retrieval module should be **read-only during reasoning**. Modern Hopfield networks, Kanerva-style sparse distributed memory, and key-value spike buffers can retrieve stored facts, rules, and prior intermediate states from a noisy or partial query without modifying synaptic weights. [arxiv](https://arxiv.org/html/2404.02463)

### Formulation

Store patterns \(\{\xi_\mu\}\) as hypervectors. Given query \(q\), retrieve:

\[
a_\mu = \exp(\beta q^\top \xi_\mu)
\]

\[
r = \sum_\mu \frac{a_\mu \xi_\mu}{\sum_\nu a_\nu}
\]

Modern Hopfield networks use an exponentially sharpened similarity kernel; Hopfield-Fenchel-Young networks extend this toward structured retrieval of multiple associated patterns rather than only a single nearest pattern. [arxiv](https://arxiv.org/html/2411.08590v4)

### Spike-native implementation

Use a **key-value spike buffer**:

- **Keys:** context hypervectors, encoded as spike-phase patterns.
- **Values:** rule vectors, intermediate proof states, or candidate conclusions.
- **Addressing:** overlap between the active query spike pattern and stored key patterns.
- **Readout:** winner-take-all or k-winners-take-all inhibition selects the retrieved value.
- **No weight updates:** storage is append-only or externally managed; retrieval does not alter synaptic parameters.

This decouples episodic memory from plastic weights, reducing catastrophic interference. Spin-NeuroMem illustrates a low-power Hopfield-based associative-memory design, while modern Hopfield frameworks explicitly support non-trainable retrieval. [arxiv](https://arxiv.org/html/2404.02463)

## Stability and homeostasis

A hybrid plastic/frozen SNN needs active control, because local Hebbian learning can create self-reinforcing loops, silence, or epileptic runaway. The evidence supports a layered control strategy rather than one global mechanism. [arxiv](https://arxiv.org/html/2401.12559)

### Control stack

| Mechanism | Purpose | Implementation |
|---|---|---|
| Dale’s law | Prevents a neuron from being simultaneously excitatory and inhibitory | Separate E and I populations with signed, constrained projections.  [arxiv](https://arxiv.org/html/2604.01295v1) |
| E/I balance | Keeps background activity in a sparse operating regime | Use approximately 80:20 E:I population balance and inhibitory feedback.  [arxiv](https://arxiv.org/html/2404.15627v1) |
| Adaptive thresholds | Prevents over- or under-firing | TA-LIF adjusts threshold upward when membrane potential or firing rate becomes abnormal.  [arxiv](https://arxiv.org/html/2308.10373) |
| Synaptic scaling | Preserves relative learned structure while controlling total drive | Scale incoming excitatory weights toward a target total synaptic strength.  [arxiv](https://arxiv.org/pdf/2504.05341.pdf) |
| Short-term depression | Provides fast, local runaway protection | Depress highly active recurrent excitatory synapses.  [arxiv](https://arxiv.org/html/2401.12559) |
| Intrinsic plasticity | Maintains neuron excitability | Adapt leak, refractory period, or threshold based on long-run firing statistics.  [arxiv](https://arxiv.org/pdf/2504.05341.pdf) |
| Bounded plasticity | Prevents runaway weight growth | Clip weights, impose decay, and require a sparse third-factor gate.  [arxiv](https://arxiv.org/pdf/2504.05341.pdf) |

A robust balancing mechanism based on short-term synaptic depression can sustain a stable balanced regime even without strong external currents, because highly active excitatory connections weaken and thereby bound excitatory activity.  Adaptive homeostatic threshold control similarly maps firing-rate deviations to bounded threshold changes, suppressing both silence and saturation. [arxiv](https://arxiv.org/html/2401.12559)

## Spiking readout and working memory

Do not collapse the reservoir state into a scalar firing rate. Preserve **which neurons spiked, when they spiked, and in which oscillatory phase**.

### Phase-preserving readout

Use three parallel readouts:

1. **Phase readout:** estimate the phase of population activity within a gamma or theta cycle; use it for VSA binding and role assignment.
2. **Temporal readout:** use exponentially decayed spike traces to preserve order and timing.
3. **Identity readout:** use a sparse binary hypervector formed from active neuron identities.

The spiking-phasor work demonstrates that phase-coded spikes can support memory, signal delay, function representation, symbol binding, and unbinding. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

### Working-memory attractors

Maintain intermediate reasoning steps in a **phasic attractor workspace**:

\[
x_{t+1} = \phi\left(W_{\text{rec}}x_t + W_{\text{in}}u_t + W_{\text{mem}}r_t\right)
\]

where \(r_t\) is a retrieved memory pattern. Calcium-based local plasticity has been shown to form recurrent excitatory attractors that persist after external stimulation ceases, while subthreshold oscillations can modulate the timing and strength of attractor formation. [arxiv](https://arxiv.org/html/2504.06796v1)

For a reasoning engine, use **bounded, externally resettable attractors**:

- A new reasoning step activates a new attractor.
- The previous attractor is copied into the non-trainable memory before transition.
- Inhibition clears the workspace when a proof branch closes or fails.
- Retrieved memories can reinstate a prior attractor for backtracking.

Threshold adaptation has also been used to suppress alternative paths during sequence replay, supporting path selection and disambiguation in spiking networks. [arxiv](https://arxiv.org/pdf/2503.21795.pdf)

## Architectural blueprint

### Proposed system

```text
Input spikes
   |
   v
 [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/) Frozen structured spiking SSM core
    - fixed diagonal/block S4-like recurrence
    - multiple timescales
    - LIF/ALIF spike generation
    - E/I balanced recurrent reservoir
   |
   v
 [arxiv](https://arxiv.org/html/2303.00066v1) Frozen VSA/phasor encoder
    - converts reservoir states into FHRR hypervectors
    - performs binding, unbinding, bundling, permutation
   |
   +--------------------------+
   |                          |
   v                          v
 [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2405.01305) Locally plastic binding / 
    rule-gating layer
    - eligibility traces
    - predictive-coding errors
    - sparse neuromodulatory gate
   |
   v
 [arxiv](https://arxiv.org/html/2509.13053) Phasic working-memory attractor
    - holds current proof state
    - supports state transitions
   |
   +--------------------------+
   |                          |
   v                          v
 [arxiv](https://arxiv.org/html/2409.05386v1) Non-trainable associative memory
    - modern Hopfield / SDM / key-value spike buffer
    - stores facts, rules, prior states
   |
   v
 [arxiv](https://arxiv.org/html/2506.06374) Sparse decision / conclusion readout
```

### Data flow

1. **Encode:** Convert symbolic tokens, relations, and numerical quantities into FHRR hypervectors; encode phases as spike timing.
2. **Contextualize:** Pass spike sequences through the frozen SSM/LSM core to obtain a temporal context state.
3. **Bind:** Use phasor neurons to bind variables, roles, operators, and current context.
4. **Retrieve:** Query the non-trainable memory with the active context hypervector.
5. **Gate:** A locally plastic layer selects which retrieved rule or fact enters the workspace.
6. **Transition:** The VSA-attractor module moves the system to the next symbolic state.
7. **Verify:** Predictive-coding error neurons test whether the resulting state is consistent with stored constraints.
8. **Consolidate:** Only successful, reward- or error-gated associations are written into the small plastic component.
9. **Stabilize:** Homeostatic thresholds, synaptic scaling, and short-term depression keep activity sparse and bounded.

### Concrete design choices

- **Core:** Frozen diagonal SSM with 8–32 timescales, LIF or ALIF neurons, Dale-constrained E/I recurrence, and spectral radius below one. [arxiv](https://arxiv.org/html/2506.06374)
- **Symbol layer:** FHRR spiking phasors with dimension \(D = 2^{10}\) to \(2^{14}\), phase-encoded spikes, and fixed binding/unbinding circuitry. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)
- **Plastic component:** Sparse three-factor eligibility learning plus predictive error; restrict plasticity to less than 5–10% of synapses. [arxiv](https://arxiv.org/html/2509.13053)
- **Memory:** Non-trainable modern Hopfield or SDM key-value store, with hypervector keys and sparse spike-pattern values. [arxiv](https://arxiv.org/html/2404.02463)
- **Working memory:** Phasic attractor with separate theta-phase state representation and gamma-phase operator representation. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)
- **Stability:** TA-LIF thresholds, E/I balance, synaptic scaling, short-term depression, and bounded local updates. [arxiv](https://arxiv.org/html/2401.12559)

## Frameworks

| Framework | Best use |
|---|---|
| **Lava** | Event-driven neuromorphic deployment, Loihi-style processes, and hardware-oriented SNN design |
| **Norse** | Research-grade SNN models, local plasticity experiments, and PyTorch integration |
| **SpikingJelly** | Large-scale SNN simulation, surrogate-gradient baselines, and dataset pipelines |
| **Brian2** | Detailed biologically constrained dynamics, homeostasis, E/I circuits, and STDP |
| **Rockpool / Sinabs** | Event-based pipelines and neuromorphic-hardware-oriented models |
| **snnTorch** | Rapid prototyping, although many standard workflows rely on surrogate-gradient BPTT and should be avoided for your constraint |

For your project, use **Brian2** for neuroscientific validation of homeostasis, E/I balance, STDP, and attractor dynamics; use **Lava** or **Norse** for the eventual event-driven implementation; use **SpikingJelly** only for benchmarking or data pipelines, not as the source of the core learning algorithm.

## Critical assessment

The central risk is not whether SNNs can represent symbols—phasor VSAs already provide a credible mechanism—but whether a purely local learning rule can discover **which rule to apply** in a novel context. The safest architecture therefore does not ask plasticity to learn symbolic algebra from scratch. Instead, it fixes the algebra and temporal dynamics, then uses local learning only to learn sparse context-to-rule and state-to-transition associations. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)

The recommended minimum viable architecture is:

\[
\text{Frozen SSM/LSM} \rightarrow \text{Frozen FHRR phasor VSA} \rightarrow
\text{local three-factor binding} \rightarrow
\text{phasic attractor workspace} \rightarrow
\text{non-trainable Hopfield/SDM retrieval}
\]

This satisfies all four constraints: no global BPTT, strict separation of frozen computation, local plasticity, and non-trainable retrieval; native spike-phase-based binding; and explicit homeostatic control. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/39106467/)