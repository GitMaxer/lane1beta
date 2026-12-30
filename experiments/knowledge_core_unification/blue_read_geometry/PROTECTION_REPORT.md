# Blue03R — old native train-read span complement motivates geometry-aware credit
Use actual eventful 516D post-A training-prompt decoder-input vectors only, one basis from first content and one from first+genuine emitted-content EOS, relative SVD cutoff 1e-6. All A24 qualified before B. Measure actual post-B first and natural EOS read energy orthogonal to that old observed train span. No held reference fitting, no W fitting, no weight access or update. The comparison below uses the more protective first+STOP basis and actual post-B training reads.

| Owner | Old basis rank | Median old A first-read residual energy outside old span | Median new B first residual energy | Median B genuine STOP residual energy |
|---|---:|---:|---:|---:|
| Same key OFF (3013) | 16 | .321 | .321 | .384 |
| Same key context (3013) | 32 | .276 | .281 | .354 |
| Separate key only OFF (3013) | 16 | .204 | .215 | .422 |
| Separate key only context (3013) | 32 | .183 | .199 | .387 |
| Orthogonal typed facet OFF (3013) | 16 | **.118** | **.572** | **.599** |
| Orthogonal typed facet context (3013) | 32 | **.088** | **.528** | **.546** |
| Independent typed facet OFF (3089) | 16 | **.118** | **.610** | **.576** |
| Independent typed facet context (3089) | 32 | **.143** | **.560** | **.537** |

The relational geometry preserves much more of the old read location while moving a larger fraction of new B first/STOP vector energy outside the old observed train span. This is precisely where a constrained local W update can acquire new contextual credit while maintaining the old observed output constraints. It complements native W crossover Blue03I (old W restored held A8/8 on byte-identical physical first input, but loses B8/8). Unlike a blanket freeze, an orthogonal complement could use approximately 53–61% of the observed new B first energy in these typed arms; actual gradient direction and native physics may not follow this energy fraction. Static first+STOP span still misses 9–14% of actual old first energy in typed arms, and is not sufficient to guarantee heldout behavior. Candidate native test must protect actual source-qualified old train read span, compare same-norm sham and ordinary writer, verify real loss updates and exact teacher-prefix STOP, address dynamic drift with bounded replay/read-span revision if needed. No native protection experiment performed here.
