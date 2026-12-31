# P342 — matched physiological rehearsal fails: frozen output weights are not enough
590 actual CPU ticks, same exact qualified P334 live wave4 starting state and frozen source Θ, local A and global W all arms. Two 16-tick short native spiking-only rehearsal waves (4 training sources, never failed independent oldfresh query) compare old-training observations vs equal-count previously learned new training examples, no local/global W updates. Exact restore between matched arms.
| Arm | Old | New fit | Held | Fresh1 | Oldfresh | Additional oldfresh2 | Negative tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline |6/6|8/8|8/8|9/12|2/6|0/6|0/4|
| Old rehearsal |0/6|0/8|0/8|0/12|0/6|0/6|0/4|
| New rehearsal |1/6|8/8|8/8|9/12|1/6|0/6|0/4|
14 vs13 actual native updates (old vs new) on same nominal 32-tick rehearsal budgets. All six old reference prompts become no_mesh_event after old rehearsal; the originally lost oldfresh query remains wrong in both arms. New rehearsal preserves new semantics but destroys much old behavior. Extra oldfresh2 baseline0, hence no independent qualified retention evidence on that cohort. Gate false. This establishes that naive rehearsal of already learned old data with frozen output weights can severely destabilize live physiological routing; no evidence of a safe corrective rehearsal. Do not mask EOS or force old answers. A later model must constrain eligibility/energy/physiological basin itself by old/new calibration before committing plasticity. No runtime/default promotion.
