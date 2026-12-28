# V67 — independent native recurrent drive calibration

02:44–02:51 UTC (implementation then actual panel 02:50–02:51).
Follow-up V63, [cross-homeostatic rule primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12214931/).
Before new test, actual fixed native E/I pools on 2 separate
calibration seeds, 6 predeclared drive × recurrent-weight
settings (.35,.6,1.0;1×,2.5×). 7200 actual native pool
steps,14400 syn clocks. Choose lowest E/I rate error.
Selected drive1.0 and2.5× recurrence; calibration E/I
.00608/.00729 target .03/.05. Thus even largest tested setting
remains below intended rates. Then fresh 3 seeds×ordinary/
mismatch×4 arms, same V63 rules with independent higher
external drive, test shift1.5 then silence. Actual 60480 pool
steps,120960 native synaptic ticks,259476 changed weight
entries. No hidden target activity, no default change.

| regime | fixed train tail E/I | cross train tail E/I | fixed/cross error |
|---|---:|---:|---:|
|ordinary|.00532/.00718|.00509/.00718|.06750/.06773|
|mismatch|.00579/.00579|.00563/.00579|.06843/.06858|

Train tail no fully silent windows, but rates remain much
lower than target. Holdout stronger drive cross no better
than fixed, silence17/18 windows for every arm/regime (only
transient residual). Native intrinsic dynamics and
particular bounded excitation fail to establish inhibition-
stabilized regime. Full cross rule has no demonstrated
benefit in these native fixtures; should not promote.
Future diagnose actual neuron target calibration, AHP,
synaptic release and sustained current parametrization
before repeating stability claims. No paper reproduction.
