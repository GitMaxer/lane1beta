# P12 — bounded spectral context conditioning instead of binary centering
P09 first three-context owner: full centering reduced actual read cosine
but yielded only 2/6 held exact vs raw/sham 3/6. Thus angular separation
alone is not sufficient. Prospectively compare two alternatives on TWO
new three-context corpora/seeds4131/4133, no retune from held outcomes:
raw, full mean centering, half mean centering (u−0.5μ), and bounded
ridge-polar conditioning. For normalized catalog columns U∈R^(24×3),
U=L diag(s) Vᵀ, T=I+ L diag((0.1/(s²+0.1))^(1/2)−1) Lᵀ.
This simply suppresses dominant shared context directions without
amplifying any raw orthogonal component (||T||₂≤1), full-rank and
κ≤sqrt(1+3/0.1)≈5.57. Normalize T u to original block norm; fixed
ridge 0.1, no training or teacher targets in operator. Unlike binary
centering, retains common axis and three-context rank, with bounded
spectral conditioning. Actual independently witnessed source catalog,
same exact current source checks; no future held targets, unchanged
cue anchor, op and raw query coordinates. Same physical joint .65 and
hard compensated native credit, fixed full 4-tick window. Six facts
two cue keys×three contexts, four fixed rounds ×6, held alternative
wrappers as P09. Assess source angles, actual native read angles,
full score margin (content vs EOS vs lexical rivals), exact+EOS, all
eventful. No B or capacity beyond 12 local qualified anchors. Do not
adopt a rule just because source cosines improve; report negative too.
