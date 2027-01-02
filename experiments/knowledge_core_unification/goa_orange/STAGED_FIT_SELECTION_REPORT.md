# CSA11 — FIT-only sufficient mean before nested model fitting

## Scope and method

Experimental detached map selection. HKB facts, current-source authority,
C/ZAP, decoder, native RACR and graph search unchanged. A cheap mean is
evaluated on exactly the outer FIT-participant folds of CSA10; when
empirical group-balanced failure ≤ .05 and clipped normalized squared
loss ≤ .25, select the mean and skip all expensive rank/ridge fold fits.
Otherwise train the prior expensive family on the same FIT groups, reuse
exact mean artifacts and apply the original cost-full decision (max FIT
failure .20). CAL remains independent and one-shot; no retry or selection
from held evidence. A mean or approximate map is only a numerical
candidate, not a measured unknown target complement.

Real HAPT and WISDM source inputs, splits, normalization and thresholds
are the exact CSA10 primary panels (30 degrees and 1.5 standardized RMS).
In WISDM local models, each outer-held actor is excluded from scaling
reference, even when present in other contexts. Repeated activity windows
are not independent participant votes. WISDM device pairing is coarse
participant/activity, not synchronized physical truth.

The model-subset refactor preserves exact CSA10 risk scores for selected
models, fallback choices and all corresponding qualification fields.
Direct full ridge only trains its final FIT model (inner lambda CV); this
strong control receives the identical strict CAL and HELD rows. The
benchmark checks selected candidate risk and every recorded qualification
field against the compressed CSA10 evidence (no held tuning).

## Actual training cost

300 FIT families, 174 sufficient-mean early stops:
- HAPT known: 34/72, endpoint: 34/72.
- WISDM local known: 106/144, global: 0/12.
- Expensive outer+final family fits skipped **3,052/5,070 (60.2%)**;
  remaining 2,018. This counts paired full and reduced-rank families, not
  individual lambda SVDs or BLAS commands.
- Actual all-panel staged total ≈129.3 s vs previous CSA10 full nested
  ≈304.7 s (cross-run, not a controlled latency comparison).
- Independent paired timing repeated the first declared split only, with
  alternating staged/nested order: 38 families, 244/696 expensive folds
  retained; total nested/staged = **3.09×** (HAPT 2.43×, WISDM 3.16×).
  Sufficient-mean median staged vs nested: HAPT 4.13 vs 280.89 ms;
  WISDM 6.39 vs 1,520.39 ms. Fallback medians 195 vs 221 ms and
  1,446 vs 1,645 ms. All candidate risk values and fallback choices exact.
  Setup, scaling, fit and outer scoring included; no hardware energy claim.
- **Direct full ridge is faster**: paired median direct 1.99 ms HAPT,
  4.17 ms WISDM. Even early-stop mean probe plus group CV is slower
  than direct final-only fit. Do not equate nested-policy savings with
  universal speed advantage.

## Quality and CAL coverage

Qualified correct/served (full denominator HAPT 720 per scope, WISDM
local known 1,131 per direction); same independent maximum CAL budget, no retries.

|scope|staged|nested CSA10 cost-full|fixed mean|direct full|fixed best rank|
|---|---:|---:|---:|---:|---:|
|HAPT known|449/460|428/440|439/450|493/510|473/490|
|HAPT held endpoint|311/320|340/350|313/320|377/390|376/390|
|WISDM local phone→watch|1041/1051|1042/1051|1025/1035|1045/1052|1063/1068|
|WISDM local watch→phone|974/988|973/988|974/988|983/989|984/989|

Staged HAPT mean served map bytes 33.91/27.00 vs nested 42.00/47.31
for known/endpoint, direct full 96. WISDM local served numeric maps
134.0/111.5 bytes vs nested 188.3/160.3, full1,248, mean96.
Global WISDM has zero early stops and exactly prior cost-full selection.
The staged HAPT endpoint policy loses 29 correct and 30 served vs
nested, and loses two correct at equal coverage vs fixed mean. Local
watch→phone fixed mean is equally accurate with lower memory. Local
phone→watch has near-nested quality and some compact benefit, but static
rank still serves 22 more correct. These results explicitly do **not**
support universal promotion. The sufficiency criterion is an empirical
FIT preference, not a coverage guarantee; carry the direct-full/mean
controls and explicit independent CAL refusals into future integration.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_staged_fit_selection \
 --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json \
 --prior experiments/knowledge_core_unification/goa_orange/risk_compute_selection_results.json.xz
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_staged_fit_paired \
 --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json
```
CSA10 reports exact archives and descriptor checksums. The compressed
full result contains all 300 FIT families, 1,008 actual policy/control
rows and prior comparison summaries; paired timing separate JSON.
Three new tests cover no expensive mean fits, no CAL retry, exact fallback
candidate parity, fit refusal and scaling lineages. This is detached
component evaluation, not native generated cognition.
