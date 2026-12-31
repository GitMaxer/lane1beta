# HDC02 — versioned source-qualified sharded MAP memory
48 independent scale panels (new seeds 8819/8821/8823/8827), fixed pointer codebook128. Compared exact same counter budget (single8192 vs 8×1024 hash or balanced) and bounded growth. Direct geometry ranks one pointer then verifies its exact source/revision commitment. Candidate not matching commitment is refused. Exact authority stores explicit key/role/context/revision + commitment and shard, not clear pointer. Raw wrong candidate accessible only opt-in diagnostics. Caller supplies old pointer proof for update/retraction. No automatic source authority or native speech use.

|source slots/seed|mode|accepted (4 seeds)|verified|capacity refused|
|--:|---|--:|--:|--:|
|256|single8192|1024|1021|0|
|256|balanced8×1024|1024|1023|0|
|512|single8192|2048|1845|0|
|512|hash8×1024|2048|1850|0|
|512|balanced8×1024|2048|1877|0|
|768|single8192|3072|2295|0|
|768|hash8×1024|3072|2252|0|
|768|balanced8×1024 cap64|2048|1877|1024|
|768|grow cap64|3072|2810|0|

All panels zero wrong **verified** pointers, not zero raw errors; refused candidates remain unresolved. Bounded balanced shard at M/D≤1/16 reduces overload but direct cleanup still noisy (~91.65% under 64 slots/shard). HDC01's joint exact recovery at tested D/M≥16 was different iterative algorithm, no general guarantee. Growth buys 49,152 counter bytes vs 32,768 fixed (+50%) at 768 and recovers 515 more pointers than single. At equal dimension, shared sharded codebook 131,072 int8 bytes vs 1,048,576 single (8×), float32 cache 524,288 vs 4,194,304 bytes; explicit authority JSON bytes also measured (not complete Python RSS). Median query batch 512 requests single .478s vs hash .219s (~2.18×) and balanced .326s (~1.47×), generation/commitment included. **Exact dictionary lookup .00009s**, far faster for exact known key. HDC geometry is not a replacement for direct exact source evidence; future use in associative retrieval/noisy geometry rather than pretending exact key map faster. Query timing single CPU, not hardware power.

## Lifecycle
New independent four seeds, 8192 randomized opportunities: 2012 insert/reactivate,1259 replacement,1253 retraction,2495 deliberate invalid mutation attempts all refused with exact state unchanged,1173 queries (1106 verified,67 refusal,0 wrong verified). 2512 stale previous receipts rejected and 132 exact complete counter/load reconstructions. Synthetic source commitment and declared provenance, not actual external authorization or cryptographic security proof. Twelve component tests passed. No native/default changes.

## Next
Verified interference cancellation / peeling. For a registered shard, only subtract previously commitment-verified pointer bindings from the residual; unverified guesses never used for cancellation. At the same accumulator dimension should recover more than top1, unlike HDC01 untrusted coordinate solver. Known directory/commitments confer explicit verification power (do not confuse with pure HDC decoding); compare direct exact hash scan, which can resolve pointer without geometry using the same codebook commitments. Later use block-local native SBC arithmetic and compare equal byte/expanded dimensions.
