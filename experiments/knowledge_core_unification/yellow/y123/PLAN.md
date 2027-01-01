# Y123 robust source-dose box forecast (diagnostic, no native gate)
Y116 independent 3511 current physiological gain forecast admitted
actual paid debt; first audited result 3/18 after wake4/18, historical
guard also3/18, two matched controls outstanding. Y120 already
showed historical directions can differ from realized native updates.
Test whether nominal full-debt admission is even robust to unknown
event incidence and dose. No change to native source selection or
firing; use only before-treatment source observations/actual historical
credit for all forecasts; actual later gradients only for diagnosis.

For fixed W and observed training-only Q, s(a)=s0+sum_i a_i D_i.
For source k and rival j, gap g_kj(a)=s_kt−s_kj, affine in a.
For independent a_i in [l,h], exact minimum of margin over the box is
min_j [g_kj(0)+sum_i min(l*d_ikj,h*d_ikj)].
Compare all15 genuine four-source subsets to independent enumeration
of all event-mask corners. Frozen-source utility is concave in a:
margin is min affine, increasing log-sigmoid is concave, negative
positive-part floor penalty is concave and nondecreasing. Thus worst
utility is attained at a corner; all corners required. A zero-event
corner is exactly no treatment, not positive improvement. Separate
strict positivity on nonempty masks and stress [0,2] dose floor.
Not a bound on changing feature/gradient direction, not guaranteed
native safety. Test original 3491 and fresh 3511 actual paid arm.
Sources: Ben-Tal & Nemirovski, Robust Convex Optimization (1998)
https://www2.isye.gatech.edu/~nemirovs/robmp.pdf ; GEM (2017)
https://arxiv.org/abs/1706.08840 ; MIR (2019)
https://arxiv.org/abs/1908.04742 . Robust forecast is our
derived design, not an asserted result of these papers.
