# Timing compatibility and intrinsic dynamics: literature map
The P43 question is narrow: whether a faster **basal AMPA attack**
during the actual local teaching update remains compatible with
native readout at the same physical time budget. These works
motivate alternatives but do not validate the Lane mechanism.

- [Fang et al., ICCV 2021, Incorporating Learnable Membrane Time Constant](https://openaccess.thecvf.com/content/ICCV2021/papers/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.pdf).
  Jointly optimized LIF membrane time constants and synaptic
  weights in supervised SNNs. This motivates treating temporal
  parameters as a learning dimension, not assuming a fixed
  faster time constant improves every task. Their parameter and
  optimization method differ from the native basal rise cap.
- [Du et al., ICLR 2025, Temporal Flexibility in Spiking Neural Networks](https://openreview.net/pdf/775b4eb993bb0d63b6615b593db1d64bfd767874.pdf).
  Mixed Time-step Training varies temporal configurations
  during training to reduce sensitivity to inference time
  structure. Their results span event datasets and deployment
  tests. Analogue for Lane, only as a **new hypothesis**: test
  predeclared alternating native cap20/cap4 presentations with
  the same teacher inventory and total physical ticks; no
  synthetic gradient or non-native logits. Evaluate both read
  modes and retained old responses. Do not equate time-step
  count with basal AMPA kinetics.
- [Enhancing time scalability of spiking neural networks with dynamic time constants](https://pmc.ncbi.nlm.nih.gov/articles/PMC12855951/).
  The authors dynamically scale intrinsic time constants with
  input speed and report generalization to speeds unseen in
  training on gesture classification and trajectory prediction.
  Source of a possible bounded time-constant control, not a
  justification to speed up all neurons or change native
  physical clocks. Lane's invariant source identities and local
  teacher credit need their own tests.
- [Learning the Synaptic and Intrinsic Membrane Dynamics Underlying Working Memory in Spiking Neural Network Models](https://pmc.ncbi.nlm.nih.gov/articles/PMC8662709/).
  Indexed primary abstract reports fast membrane dynamics
  important for encoding and slower synaptic dynamics for
  maintenance. Offers a reason to keep the attack/fall constants
  distinct; full article was not accessible in this pass.
 
P43 therefore compares train4/read4, train4/read20, train20/read4
and train20/read20 on matched actual owners. A change in the
count of scored native learning positions is not by itself
improved semantic competence. True paired context accuracy,
full learned EOS, retained earlier exact responses, and negative
panel behavior are separate metrics. No transfer of published
benchmark numbers to this organism.
