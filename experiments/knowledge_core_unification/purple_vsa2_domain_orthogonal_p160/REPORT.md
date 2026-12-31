# P160 — Source-qualified domain orthogonal vocabulary: NO-GO

Fresh actual BPE source fixtures, 48→80→128 lexicals, 384 addresses. Independent source/domain qualification before restricted code vocabulary; Walsh stable ordinal within domain, random lexical/domain bindings, independent support veto. No global interchangeability.

| Seed | Keys | D256 domain mode | Correct | Global512 correct | Old retained | False accept | Signal+estimated compact sign bytes |
|---|---:|---|---:|---:|---|---:|---:|
|10681|144|random|143|144|0/0|0|24672|
|10681|144|walsh|141|144|0/0|0|20352|
|10681|240|random|236|240|142/143|0|41056|
|10681|240|walsh|231|240|141/141|0|33856|
|10681|384|random|372|384|233/236|0|65632|
|10681|384|walsh|372|384|231/231|0|54112|
|10687|144|random|140|144|0/0|0|24672|
|10687|144|walsh|144|144|0/0|0|20352|
|10687|240|random|234|240|138/140|0|41056|
|10687|240|walsh|231|240|141/144|0|33856|
|10687|384|random|367|384|229/234|0|65632|
|10687|384|walsh|369|384|228/231|0|54112|

All 384 final global512 correct on both seeds; Walsh 372/384 and 369/384; domain random 372/384 and 367/384. No wrong answers or false accepts, but refusals and old losses prevent adoption. Walsh estimated packed storage ~54,112 vs global512 ~131,264 bytes; implementation currently stores dense transient-style code matrices (196,608 B), so estimate not actual resident memory saving. Orthogonality only between sense codes does not cancel interference from other random lexical bindings. Next test successive numerical interference cancellation with all global labels and independent veto. No default.
