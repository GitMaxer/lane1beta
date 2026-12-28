# PR19 Phase 7 excess-only feedforward PV clamp — detached native qualification (NOT_ACCEPTED)

Base `1a315fda486a8a5828c61570eee869ab42735065`; proposal `e863514e32514aca9e23407d79db91eddbd55ad4`. **No production source edits, default activation, source re-pin or live weight updates.** Probe uses the SHA-pinned literal native `CorticalColumn.step` source and inserts only the branch's proposed per-sample mean basal conductance shunt immediately after existing delayed PV. The scoped method is always restored; instrumented stock is compared against literal stock (12/12 whole owner, frame, score, selection and ATP bytes exact). It logs raw drive/shunt and effective incremental PV conductance *after* existing E/I scaling and cap. No labels passed to native selection.

## Controlled native setup

Actual 3x128 CPU Flat, seed17 calibration and matched seeds29/53; forced controlled capacitance .1 and FF strength2, fixed route [0,1], 6 physical `life.present` windows ×3 ticks, `SpikingLanguageLoop.predict`, no plasticity. Distinct input amplitudes .001 (low drive), .1 (normal), 1.0 (high-drive burst); additional true eventless control uses fixed high threshold at .1 input. Low-drive fixture still fires synchronously due controlled capacitance, **not** a true quiet state. Spike rate, >50% zone-ticks, native eventful score/argmax selection, full state, physical frames, ATP and local neuronal energy recorded. These are native mechanism probes, not natural BPE/learning or held-out language quality.

Stock normal max pre-shunt mean drive=9.325. The branch fixed thresholds (1, 1.5, 2) and DC gain .5 are measured unchanged. A predeclared stock-only calibration rule (1.1×maximum normal drive on seed17) fixes threshold **10.257445240020752**, gain1, for seeds29/53 and fresh seed71. No tuning on evaluation seeds.

## Main result (identical event counts on seeds17/29/53)

| Arm | Normal spike total / eventful windows | Burst spike total / eventful windows | Burst >50% zone-ticks |
|---|---:|---:|---:|
| Stock | 1536 / 6 | 1536 / 6 | 12 |
| DC .5 | 256 / 1 | 0 / 0 | 0 |
| Excess threshold1 gain.5 | 256 / 1 | 0 / 0 | 0 |
| Excess threshold1.5 gain1 | 256 / 1 | 0 / 0 | 0 |
| Excess threshold2 gain1.5 | 384 / 2 | 0 / 0 | 0 |
| Calibrated threshold10.257 gain1 | 1536 / 6 | 256 / 1 | 2 |

Calibrated clamp gives zero measured shunt and exact owner/frame/selection/energy parity in normal and true eventless controls on all seeds. Yet it eliminates five of six eventful burst windows, and remaining firing still reaches peak rate1.0. Selection changes in the surviving burst window. Fresh seed71 independently reproduced normal/true silent byte parity and burst 1536→256 spikes, 12→2 burst zone-ticks, 6→1 native decisions (stock token2 throughout, only surviving candidate token18); measured summed ATP delta -0.05420→-0.00363, primarily explained by suppression. This does **not** establish energy-efficient useful activity or language improvement. The fixed thresholds fail even normal input because calibration units/scale vary; their savings arise largely by silencing useful events.

## Prespecified exploratory lower gain frontier

Frozen threshold10.257 on calibration seed17, lower gains `.01,.025,.05,.1,.25`. Gate predeclared before this separate sweep: all six eventful decisions survive and >50% burst-zone ticks decline. Gain .01 obtains 704 spikes, 4 burst zone-ticks, 3/6 eventful decisions; each other gain obtains 256 spikes, 2 burst zone-ticks, 1/6 decisions. Peak still1.0 across all. **No admissible gain**, nothing selected for holdout promotion. Fresh gain1 test is an independent negative-control confirmation, not selected-policy validation. The mechanism's uniform mean-derived shunt across all cells can silence the whole population rather than selectively taper a burst; a local cell-resolved alternative would require a new hypothesis and separate qualification.

Reproduce `PYTHONPATH=.:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/probes/phase7_pv_research.py`. `native_controls.json.gz` contains all matrix/sweep and fresh-control hashes, per-tick observations and state/selection/energy receipts. 8 direct tests pass, including invalid controls, exception-restored scoped source, fresh seed71 actual normal byte parity/high-drive loss of decisions and true zero-event control. Full matrix peak RSS300820 KiB, fresh control similarly bounded, test peak310808 KiB. No CUDA, no G3, no promotion.
