# V23 — projected temporal eligibility, explicit state-cost frontier

Start ~01:06 UTC, actual fresh receiver on research branch. V22 found
multi-event delay attribution promising for direction but expensive and
ambiguous. Test a train-only shared presynaptic subspace, without using
reward identity or test features for basis construction. Distinct from
low-rank RTRL: [KF-RTRL, NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/dba132f6ab6a3e3d17a8d59e82105f4c-Abstract.html)
and [OK, ICML 2019](https://proceedings.mlr.press/v97/benzing19a.html)
approximate recurrent influence gradients; here we compress already
observed native contact eligibility increments, not full gradients.
[SK-RTRL, 2026](https://www.sciencedirect.com/science/article/pii/S0925231226029413)
and [versioned code](https://github.com/sonaradarcn/sketched-rtrl) motivate
a future independently measured sparse-plus-sketch influence study,
not a claim that our projection meets their method or guarantees.

A signed native matrix increment g is projected as gP, for shared
column-orthonormal P in R^(n_pre × r). Five finite-state FP32 channels
store temporal codes. At readout, reconstruct each ZPᵀ and apply actual
native contact mask M, fit age-dependent linear coefficients on training
examples only. Compare PCA of sum gᵀg vs fixed DCT at each same rank,
parallel exponentials vs cascade, full FP32 implicit identity,
full FP64 and native FP32. Every arm sees identical actual native
observations; neither target nor age is used while updating bank.
All costs count dynamic FP32/64 state, stored basis tensor and persisted
coefficient tensor, excluding already-owned native mask, Python objects,
training data and transient decoded channels. Implicit identity path
actually has no basis tensor. These are additional detached candidate
bytes, not observed memory saved in a live organism.

## Findings

Fresh 3/3 train/heldout seeds; 90 calibration /72 heldout trajectories,
810 actual native increments, 20,736 local synaptic ticks, 162 stock
reward calls. 21 evaluated arms, no eventless increments. PCA retained
training presynaptic energy rank1 .53289, rank2 .62237, rank4 .78079.

| Arm | Total tensor bytes | Separated relative error / cosine | Adjacent relative error / cosine |
|---|---:|---|---|
| native fitted | 268 | .77557 / .78786 | .79153 / .81405 |
| rank1 PCA cascade | 252 | .81916 / .68573 | .84650 / .71382 |
| rank1 DCT cascade | 252 | .81433 / .69186 | .83744 / .72739 |
| rank2 DCT cascade | 444 | .79535 / .71609 | .83516 / .72482 |
| rank4 PCA cascade | 828 | .76084 / .76081 | .80191 / .76231 |
| full FP32 parallel | 1340 | .71006 / .82310 | .73091 / .83409 |
| full FP32 cascade | 1340 | .66659 / .85069 | .72762 / .84481 |
| full FP64 cascade | 2680 | .66659 / .85069 | .72762 / .84481 |

Full FP32 matches aggregate FP64 metrics to 1e-8 scale; not byte
identity. Full FP32 improves mean error on both regimes on this panel,
but costs 5× the native fitted tensor budget. Rank1 at comparable
bytes is **worse on both**, rank2 does not rescue and rank4 offers
only a separated magnitude tradeoff. No low-rank replacement
admission; no advantage of PCA over fixed DCT consistently. A good
aggregate spectral fraction alone is insufficient to preserve actual
contact-specific learning. Mask reconstruction enforces zero off-mask
contribution but does not restore lost information.

14 focused CPU tests including V18 and V22 regressions. Independent
FP64 control with full-rank identity, exact no-basis identity storage,
strict clock and finite checks, train basis signs and mask returned.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_projected_credit.py tests/test_research_cascading_credit.py tests/test_research_delayed_credit.py
python tools/probes/deep_research_v_projected_credit.py --output-dir /tmp/v23
```

Next V24: exploit native singleton outer-product structure with an
explicit **time-tagged bounded factor log**, exact-tick lookup and
abstention for overwritten events. Compare FIFO vs temporal spread
without looking at future reward age, and measure stored factor error
against actual native eligibility changes. No native write proposal
until actual masked/batched/ACh/storage contracts are qualified.
