# Y126 actual source-group heldout physical drift transport
Use one unique matched Y117 midpoint (both owners exact observed
same W/features, not two independent observations). 36 actual
source feature pairs, four leave-entire-context-out folds (27
source pairs fit /9 held source). Frozen midpoint W, no held
wrapper feature or authority substitution. Compare predeclared
identity, mean translation, fixed relative ridge residual
rather than fitting W or using actual future teacher gradient.

| Model | Feature displacement error | Cosine | Margin MAE | Actual top1 agreement |
|---|---:|---:|---:|---:|
| Identity |.270028|.990731|.080318|31/36|
| Translation |.230022|.993248|.061502|33/36|
| Ridge .01 |.220780|.993907|.063532|33/36|
| Ridge .1 |.209194|.994517|.058266|33/36|
| Ridge 1 |.202885|.994775|.052055|34/36|

All36 current read feature hashes changed, identity error
nonzero. Largest prespecified regularization predicts geometry
25% better and margin MAE35% better than identity; 34/36 actual
winner agreement vs31. Actual midpoint target correct27/36,
identity predicts32 and ridge1 predicts29; no model fully
matches actual current feature/decision. Common drift is
partially transferable across original contexts on this seed.
This is source-only detached diagnostic of real physically
observed features, not actual inference/teacher feature
recovery. No best model tuned on a second seed; future
independent source observations needed. No live substitution,
default or main change.
