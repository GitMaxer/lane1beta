# P232 — Actual full-window recovery restores events, not semantics
Two independent fresh owners, isolated corrected P222 package, all six arms complete. 5,808 actual native CPU physical ticks (1,944 training; 3,864 evaluation). Default adaptive, fixed full4, fixed full4 plus native recovery; no answer injection. Both evaluation modes measured in same matched adaptive/no recovery and full/no recovery conditions.

| owner | arm | updates/80 target positions | eventless | genuine recovered tokens / extra windows |
|---|---|---:|---:|---:|
|11527|adaptive|39|41|0/0|
|11527|full|77|3|0/0|
|11527|recovery|80|0|1/1|
|11533|adaptive|32|48|0/0|
|11533|full|76|4|0/0|
|11533|recovery|79|1|4/5|

**NO-GO**: all old/fresh-held and all new/held free answers zero in both evaluation modes, at both milestones. No qualified old acquisition. Complete physical event recovery is mechanically real and useful for localization, but not a sufficient semantic gate and costs substantially more physical windows. No runtime/default change.
