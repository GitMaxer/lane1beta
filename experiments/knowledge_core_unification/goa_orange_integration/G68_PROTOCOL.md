# G68 — early verified mixed-pair resonance
Motivation: G66 mixed constraints recover genuine additional exclusions
but scalar bounded optimization is costly. Same family-dual prerequisites,
pair order, row and pair caps. Test a new pair-fast path: evaluate verified
midpoint and then at most four derivative-directed bisections on the
concave pair envelope. If no certified exclusion, use unchanged G66
bounded optimization; do not conclude feasibility from a failed proposal.
Every exclusion is still checked by the independently recomputed tangent
certificate. Record scalar evaluations and all fallback calls, pair and
dual counts; compare same MHEALTH held cases, exact strict matches/no false
oracle decisions, per-fold speed. No default until external speed gain.
