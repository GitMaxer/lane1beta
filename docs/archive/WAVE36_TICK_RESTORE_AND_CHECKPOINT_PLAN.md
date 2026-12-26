# Wave36 — tick restore admission and bounded checkpoint planning

Scope: independent CPU experiments on a small native organism, exact Wave35 parent. No G3 or GPU claim.

## Restore integrity
The parent reproduced partial state application when a root was missing and when malformed RNG state failed after owners were restored. NumPy negative keys could be silently converted; reward could mutate an organism already latched as torn. Restore now preflights root geometry/identity, tree references and component layout plus CPU/Python/NumPy RNG inputs; CUDA state geometry is checked if CUDA is initialized. Unexpected application failure latches fail-stop; reward, credit and settlement cannot proceed through a torn state. This is not a guarantee of transactional recovery from OOM or every invalid nested semantic field. A valid restore is needed to resume.

All 12 new restore regression cases fail on the parent and pass with the patch. Combined adjacent CPU suite: 46 passes. Independent alternating restore measurement: median 12.871 → 22.634 ms, 20/20 complete raw snapshot SHA equal; the explicit restore path incurs 1.76× overhead. No ordinary tick scan was added.

## External trainer memory planner
The offline single-level planner accepts up to 64 per-step checkpoint and recomputation-activation byte estimates. For partitions, it minimizes sum of persistent snapshot bytes plus maximum segment activation bytes, then segment count. It finds the exact optimum within that model using a finite enumeration of interval activation caps and a DAG minimum-cost path. Each step is recomputed once. Eight tests (including 160 exhaustive small comparisons) validate optimum and admission. Uniform abstract example: 210 → 90 modeled bytes. On sampled actual 2×32 native snapshots (1.27–1.29 MB tensor payload) versus 1200-byte physical event frames, one segment is optimal; the event frame is not a differentiable activation-memory measurement and this is not a measured VRAM saving. No runtime or trainer default changed.

Foundations: [Revolve](https://doi.org/10.1145/347837.347846), [optimal program reversal](https://journal.austms.org.au/ojs/index.php/ANZIAMJ/article/view/616), [PyTorch checkpoint RNG handling](https://docs.pytorch.org/docs/main/utils/checkpoint.html), [CPU RNG state](https://docs.pytorch.org/docs/stable/generated/torch.set_rng_state.html), [CUDA RNG state](https://docs.pytorch.org/docs/stable/generated/torch.cuda.get_rng_state.html), [reproducibility limits](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md). This bounded planner does not implement multilevel Revolve or claim optimal full BPTT execution.

## CI test portability
Wave35 CI collection lacked SciPy. Its independent metabolic integral reference now uses fixed 64-point Gaussian quadrature from NumPy, already installed in CI. The physical implementation is unchanged.
