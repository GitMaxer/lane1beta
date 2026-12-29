# Blue03Q — constrained train-only first-read credit feasibility
Detached linear least-squares residual on actual native training-panel first-read vectors and actual full-vocab scores, no runtime W reconstruction, weight write, EOS intervention, held-out fitting or native generation. Eight observed A/B teacher-token columns (four event colors); minimum-norm residual seeks fixed .10 margin for known training target against original full-vocab competitor, preserves other fitted target columns' training scores. 1e-6 fixed relative cutoff. Held scores are just algebraically evaluated with this hypothetical delta, not claims of native learned responses.

| Native owner | Rank of eventful training read matrix | Residual fit error (Frobenius) | Hypothetical delta W Frobenius | Held native → detached first target correct |
|---|---:|---:|---:|---:|
| Same-key OFF | 8 | 10.64792 | 3.6429 | 8→8/16 |
| Same-key context | 32 | ≈0 | 197.3914 | 8→9/16 |
| Facet key-only OFF | 16 | ≈0 | 214.7873 | 8→16/16 |
| Facet key-only context | 32 | ≈0 | 101.4777 | 8→12/16 |
| Orthogonal facet OFF | 16 | ≈0 | **.3873** | **11→16/16** |
| Orthogonal facet context | 30 | ≈0 | .6088 | 12→12/13 available |
| Same-key event OFF | 8 | 2.39523 | 1.2135 | 8→8/16 |
| Same-key true location | 16 | ≈0 | 35.6678 | 8→16/16 |
| Same-key swapped location | 16 | ≈0 | 38.4141 | 8→16/16 |

The exact equal-read collision is inconsistent with separate supervised margins. Tiny but actual distinct context or key-only geometry can be linearly fit on observed read vectors, yet may require orders of magnitude larger raw score correction than orthogonal relation geometry; facet OFF requires about 555× smaller Frobenius delta than key-only OFF in this fixed cohort and achieves the same hypothetical held first-content count. Norm is a detached numerical comparison under same fixed source scale and objective, not physical plasticity cost. Context-conditioned mapping exposes a learnable signal but current native credit did not exploit it. This supports a bounded next-stage native learning rule qualified in actual eventful read-space and relation-aware old/new protection, not replacing the native decoder with external predictions. Fresh native W restoration in Blue03I independently localizes old/new mapping interference: old W rescues all held A with exact same first features but loses B. No strict native EOS/retention conclusion from this detached fit.
