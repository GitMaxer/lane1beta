# P183 — Sparse certified spill: qualified density prototype

Fresh actual BPE scale stress. Keep immutable logical root groups24; local full-global numerical peeling certificate; remove only numerically weakest unresolved key at a time, collect into independent domain-local bounded overflow. No source answer cache, no held adaptation, root IDs stable. Compare fixed16.

| Seed | Keys | Mode | Correct | Old retained | Physical pages | Local spills | Signal+packed bytes | Compile s |
|---|---:|---|---:|---|---:|---:|---:|---:|
|10897|384|fixed16|384|0/0|24|0|41056|0.051|
|10897|384|sparse24|384|0/0|18|0|34912|0.067|
|10897|768|fixed16|768|384/384|48|0|82016|0.066|
|10897|768|sparse24|768|384/384|38|4|71776|0.255|
|10897|1536|fixed16|1508|768/768|96|0|163936|0.211|
|10897|1536|sparse24|1536|768/768|77|53|144480|0.762|
|10903|384|fixed16|384|0/0|24|0|41056|0.036|
|10903|384|sparse24|384|0/0|18|0|34912|0.075|
|10903|768|fixed16|768|384/384|48|0|82016|0.119|
|10903|768|sparse24|768|384/384|38|5|71776|0.271|
|10903|1536|fixed16|1536|768/768|96|0|163936|0.144|
|10903|1536|sparse24|1536|768/768|77|51|144480|0.619|

Both gates PASS, 3072/3072 final, no old losses, no wrong/negative acceptance, logical roots stable. Final 77 physical pages vs96 fixed16; signal+compact code 144,480 vs163,936 B (11.9% saving), safe fixed8 262,240 B from prior scale (~44.9% saving), global512 524,480 B (~72.5% saving). Additional compute ~0.20–0.21 s vs fixed16 ~0.09–0.10 s, offline certification ~0.62–0.76 s. This is memory density/accuracy tradeoff, not universal throughput gain. All logical evidence retained and source scope independent. No default.
