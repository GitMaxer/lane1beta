# P355 — источник интерференции до local readout
219 actual native ticks, exact rollback checks 68/68, zero full restores. Same exact constructed 12109 checkpoint, identity readout (A=0), labels do not influence output.
| arm | old6 | A6 | true marker/correct tuple of12 |
|---|---:|---:|---|
|stock|4|2|0|
|residual-only|3|2|0|
|local-only|2|2|2|
|combined|2|2|2|
Purely physical local receiver already loses two prior stock correct old responses; removing source residual alone does not restore. Residual alone loses one. All four arms preserve same unsupported hypothetical stock answer, no local adapter. Physical coupling can damage memory even with W frozen and A=0; guard source intervention separately rather than assume typed source fixes stability.
