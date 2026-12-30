# Scoped hierarchical/contextual low-rank chart core — first qualification

Scope: detached research inspired by MDK W25–26/A18–30, ZANO relational fibers, Frontier #61, not a native trainer or semantic truth engine. Main c6e3abbd86…; MDK exact27112a65c6c6093aba9c50a81d75fc2127062e2d; ZANO9c35f53… context. `ScopedCharts.fit` accepts known typed category/context/counterpart index rows and supplied observed parent IDs; `extend` learns only a new category's rank coordinates from disjoint fit/selection/calibration observations. Original chart arrays are read-only backed by bytes, all previous scores/predictions unchanged. Unknown output for unadmitted scope or new category before observation. `raw` is detached research comparison only, not admitted inference. Stable category ID is an append-only address; parent identity and source row key are supplied metadata, not inferred semantic facts or proof of authentic external observations. No files/owner/checkpoint handling. Geometry cannot confer truth.

Fresh synthetic worlds seeds701/709/719 × shared/mixed/arbitrary, 24 old +4 new category IDs, 4 contexts×48 partners, 4 parents. Old per category/context 28 fit/8 select/6 cal/6 test; new8 fit/6 select/6 cal/28 test. Split unique tuple key, no test selection. Context-specific model choice between shared and local ALS rank3 using selection improvement≥15% over parent/counterpart baseline; new scoped admission requires old qualified context, min 4 independent fit/select/cal, same fixed improvement. Empirical residual quantile, not a finite-sample confidence guarantee (n=6 may clip rank). No new scope before observations. Duplicate, overlap, foreign category, nonfinite/bounded input and joint factor-work checks, immutable decoded buffers, same base digest; 3/3 tests PASS, full11.026s RSS32008KiB.

| World | Local new admitted / total | Local conditional RMSE | Full refit admitted / total | Full conditional RMSE | Parent baseline raw RMSE |
|---|---:|---:|---:|---:|---:|
| shared |1176/1344|.35128|1344/1344|.35332|.87454|
| mixed |896/1344|.33639|1008/1344|.34000|.97705|
| arbitrary |0/1344|N/A|0/1344|N/A|1.19965|

Old 1728/1728 shared and1296/1728 mixed accepted; all all-arbitrary old scopes refused. New 42/48 shared and32/36 structured mixed scopes admitted; all60 arbitrary scopes refused (48 all-arbitrary +12 mixed random). This is finite synthetic panel only. New observed interval hits1011/1176 shared,815/896 mixed; empirical uncertainty not guarantee. Full refit new accepts more, and local raw scores in refused scopes are not truth. Postflight common admitted scope rows same coverage: shared local .35128 vs full .35986, mixed .33639 vs full .34336. No general accuracy superiority. Old raw and gated predictions bitwise exact 9/9; full refit raw shared/local score drift .072–1.247 across worlds (not necessarily harmful, no blanket refit-negative claim). Local 4 category update .0052–.0190s vs full refit .44–.73s typical, measured unequal admission quality and no pipeline acceleration claim.

Hierarchy prior ablation on same accepted rows (detached, no tuning): shared correct parent .35128 vs zero .34724/wrong .34686; mixed correct .33639 vs zero .33996/wrong .36166. Thus supplied parent prior sometimes helps, not essential or discovered semantic hierarchy. Numeric old chart22848B +480B new coords (full23328B); metadata dominates: witness-key set deep Python estimate776408→958680B for 3840→4352 actual keys, not a total-memory compression result. Tuple witness key only valid under unique synthetic coordinate observation assumption; authentic source IDs, multi-observation provenance and revision/contradiction are separate unified core obligations.

Prereg correction: first actual run mistakenly used `RANK+1` arrays (effective rank4) although protocol specified rank3. Preserve exact `scoped_charts_rank4_preflight.py` and `raw_rank4_preflight.json` as exploratory, not promoted. Rank4 much stronger (.11084 shared/.21826 mixed local), likely because frozen sampled per-column centers introduce an extra affine rank under incomplete observation. Corrected only rank dimension, same fixed sources and gates; final report is strict rank3. Principled future independent hypothesis: jointly fit explicit per-column intercept under masked ALS, rather than spending extra latent rank; new fresh seeds required. No post-test selection.

Exact final SHA256:
- scoped_charts.py e8b4a23332e95170469c250a239c4b082e3abb386498b9ce070c17eafbc2d22b
- benchmark.py 10184521ea3d0c2a285e2b92588b70716b9b5f25d081bef9560da67f07dda5bf
- test_scoped_charts.py 81deb2f83dfd3fcb4a071e94189b315f3019a2794a861bba3514035a7075c5e0
- PREREGISTRATION.md 2a222f1c52ece3526c1741e1e63f086438aefddac67544227df2b210b67f8082
- raw.json 635850a30ed4ecb60d4899248b1bf39a95c7bda689863d4f1db7de401b41d4a8
- postflight.py 97edbd0314f227d8595c927d565e8d7e388816980cc87012b1c95e484f6170d3
- postflight.json dd5efec9daa700892ec6acf933d34e5d4f36be65e6a4645592d551fab3129368
- rank4 preflight source d3adda2f2ffea2c74dd7182244cff06560adde2fbb03b517441a9123b7e119ef, raw bf83531cc73a8bb20da550355acd4eb40258e13d6b3ba46becc9bf720b12302c

Reproduce in this directory with `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q test_scoped_charts.py` and `python benchmark.py raw.json`, `python postflight.py postflight.json` under same env. No native/GPU/main/branch writes.
