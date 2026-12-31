# Y267 · Explicit bounded gain alternative to keep next-step support (negative against simple control)

For Y266 qualified interpolated operator, current output is affine in gain within each bracket: y(t)=y₀+t d. Future certificate norm and leverage constraints are convex quadratic inequalities in t. Intersect each bracket with the allowed max requested deviation .15 and next requested gain's independent certificate support; project requested gain into each feasible interval, verify actual stock candidate and subsequent support. An alternative is explicitly labelled with requested/realized gain and distance, never silently substituted, never execution permission. If no feasible candidate, refuse. This is gain scheduling for a hypothetical controllable physiological amplitude, not changing a semantic fact.

18 actual stock anchored M panels (3 seeds ×256/512D ×curvature0/.025/.075), 1728 held eight-hop paths. Original request vs analytic alternative vs simple matched ±.15 control:
- Linear 576 paths: 254/258/259 complete; 40 adjustments, max .14877; successful adjusted requested L2 .000507, realized true gain L2 1.77e−9.
- Curvature .025: 254/258/259, 40 adjustments; requested .02862, realized .02837 L2.
- Curvature .075: 5/6 source qualification, 224/227/228; 29 adjustments, max .14416; requested .08152, realized .08143.
Combined 732→743 completed vs simple 746. **No superiority over simple ±.15**, keep diagnostic-only; the optimization is not an autonomous gain scheduler. Small L2 differences from the originally requested law are explicitly counted, not relabeled as semantic success. Initial benchmark exposed strict native float input at numeric boundary and separately a failed calibration panel; repaired numeric type conversion and recorded unqualified panel rather than dropping it. No thresholds/held data changed.
Two local tests for convex inequalities, actual next support, realized true law and revoked source.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y267.test_controller`; `python -m experiments.knowledge_core_unification.yellow.y267.benchmark /tmp/y267.json`. [Raw data](results.json).
