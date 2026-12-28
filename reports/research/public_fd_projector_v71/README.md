# V.71: bounded Frequent Directions on real native BPE teaching receipts

Research-only. Primary sources: Ghashami et al., [Frequent Directions](https://arxiv.org/abs/1501.01711); Shi and Phillips, [A Deterministic Streaming Sketch for Ridge Regression](https://proceedings.mlr.press/v130/shi21b.html), AISTATS 2021. This is a conservative covariance FD experiment, **not** a reproduction of their full ridge algorithm.

For real teaching feature rows (X), keep rank-cap (B), shrinking retained singular values by the discarded squared singular value. Check positive-semidefinite error (0\preceq X^TX-B^TB\preceq (\sum\delta)I). Compare a sparse full cross (X^TY) with its projection into the retained span; solve regularized covariance systems without a dense persistent Gram matrix. All native teacher captures roll back; actual native free decode runs with candidate readout only. No injected tokens/answers in free generation.

## Results

The predeclared colors-order inventory (1579, 1583) yielded 72 actual eventful teaching rows over 336 physical acquisition ticks and 50 public tokenizer differential checks, but both native proposals detected duplicate prefill signatures and abstained. No fitted weights or free results can be reported for those runs. Failure receipts are retained here.

A separately marked **mechanism reserve** uses the already known V62 materials inventory and seed 1447 (independent physical reacquisition, not independent generalization evidence). See [reserve raw and summary](../public_fd_projector_v71_reserve/). 36 eventful rows/168 physical teaching ticks, 8 held-out actual free cases per arm, 25 public tokenizer checks. Native ridge vs exact subspace bit-identical. FD covariance error bound held within FP64 tolerance; negative minimum eigenvalues were numerical (~4e-15).

| Arm | Persistent statistics tensor bytes | Max covariance error / bound | Max teacher-score difference vs ridge | Actual complete answers / 8 |
|---|---:|---:|---:|---:|
| Exact native subspace | 160,456 | 0 / 0 | 0 | same weights as ridge (0/8) |
| Dense stats ridge baseline | 3,317,080 | 0 / 0 | 0 | 0 |
| FD8 full cross | 53,704 | 5.0443 / 5.0512 | 1672.39 | 0 |
| FD8 projected cross | 53,704 | 5.0443 / 5.0512 | 3.8423 | 1 |
| FD16 full cross | 86,728 | .887061 / .887061 | 195.804 | 0 |
| FD16 projected cross | 86,728 | .887061 / .887061 | 1.8059 | 0 |

FD8 stats ~61.8x smaller than dense, FD16 ~38.2x; ratios exclude output weight, transient solves and allocator overhead. Projected cross dramatically reduces error but not reliable free transfer. The unprojected cross can be amplified in discarded directions; the covariance guarantee alone is not a prediction guarantee. No complete matched reverse-order pair in any arm. Exact V62/66 statistics remain preferable while feasible; bounded FD remains a research alternative, no default/runtime change.

Reproduction: `python tools/probes/deep_research_v_public_fd_projector.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/public_fd_projector_v71`, then `--inventory materials --seeds 1447 --output-dir reports/research/public_fd_projector_v71_reserve`. Public GPT-2 assets and isolated dependencies as in V27/V62. Unit tests: `tests/test_research_fd_projector.py` (2 passed). No release permission.
