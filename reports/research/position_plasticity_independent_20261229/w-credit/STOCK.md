# Actual projector-write phase localization (stock observer)
Two actual stock replays on previously exposed 302 and 304, exact prior full acquisition receipt, full pre/post state dictionaries (including W, encoders, owners and vocabulary), and exact native training receipts. Primary contrast uses only the two exact trained source forms under factor cue. Off cue and actual old literal teacher onset are secondary observers. Both role first-read diagonal hashes against reconstructed W verify exact 50,257-token native output. No held-out query used to select the phase.

|Seed|phase|actual W writes|actual total Frobenius update norm|garden/quiet net|garden/path net|
|---|---|---:|---:|---:|---:|
|302|onset|8|2.89310|+0.42242|+0.21670|
|302|continuation|12|2.70930|−0.37154|−0.83992|
|302|EOS|8|1.74975|−0.00004|−0.00378|
|304|onset|8|2.89719|+0.1649|+0.0914|
|304|continuation|12|2.67248|−0.4715|−0.8459|
|304|EOS|8|2.00507|+0.0001|+0.0001|

Exact scalars, harm/repair components, first crossings and chronological rows in selection.json and the two stock JSONs. For 302 continuation, the quiet contrast gross harmful ≈−0.372 and helpful +0.0004; for 304 gross harmful −0.4726 and helpful +0.0011. Path is uniformly adverse within the observed continuation group (minor rounding may show zero helpful). The EOS small quiet change differs in sign across seeds. The **predeclared phase selection selects continuation only**: for both actual rivals and both seeds, negative net exceeds 1e-4. Onset has positive contributions, not a phase to freeze. More continuation writes than onset, but continuation has lower total actual update norm in both seeds. This is not a simple excessive norm finding.

304 factor garden/quiet fixed contrast crosses +0.08655→−0.04129 at native write index18 (zero based), wave3, long-response lesson1, pos1, target garden (shared onset/continuation token). Same lesson ends negative −0.04103 and no later sign recovery. In 302 factor exact source there is no sign crossing: net +0.05084 vs 304 −0.30649. Both exhibit adverse continuation effects and garden/path net negative. Previous heldout inversions remain separate evidence. Old literal teacher fixed quiet contrast declines in both, but remains positive; that is not absolute acquisition.

Actual pre/post contrast updates verify the local SGD rank-one formula at max residual 4.67e-8, no unaccounted W-write gap, exact telescoping, independent endpoint check against the previous offline W-only experiment within 2e-5. Stock role inference results referenced from previous exact post-state; no new role panel ticks counted. 1,860 actual simulation ticks and 212 SLL updates including repeated acquisition; 56 verified physical role W updates, 24 actual continuation writes. 5 math/guard unit tests passed. No GPU or new independent corpus. Prospective guard/sham runs are separately preregistered, no outcome claim yet.
