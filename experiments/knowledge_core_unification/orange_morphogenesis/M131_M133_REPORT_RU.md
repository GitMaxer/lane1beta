# M131/M133 — source-bound cue ledger и prepared candidate authority
Ассоциация 64D cue допустима только к текущей admitted measured
SUPPORT record. Cue query returns bounded set with current physical
field, physical proof, lexical proof, policy and current generation.
No direct answer or actuation. Revoking source removes its
cooccurrence; explicit refresh invalidates old candidates. If a
physical domain no longer has sufficient independent SUPPORT,
its lexical rows cannot contribute to candidate scoring.
M133 caches exact current field/proof and cue matrix in trusted
process-owned authority; canonical checks during install/update,
not entire inventory hashes per query.

3 WISDM panels, 285 actual support records and authored cue
cooccurrences. 162/162 distinct cue queries and 50/50 accepted
requalifications exact vs canonical. 3 source revocations:
50/50 stale rejected, 162/162 new candidate exact, one association
removed each. Median prepared query CPU 1479–1938× vs unoptimized
canonical repeated full source validation; excludes compilation
and lifecycle. This is not a full organism throughput measurement.
Seen held (486 recordings): 450 accepted, 288 physical domain in set,
14 wrong among 302 qualified physical observations, 148 physical
unqualified; 36 refused. Anchor/synonym 0/486 accepted each;
unsupported authored OOD 2/36 accepted. Thus ledger provides source
truth and explicit candidate uncertainty, not unseen lexical
semantics. M135 requires independent physical witness to select
one candidate and only then handoff native rich afferent.
`M131_M133_DOMAIN_CUE_LEDGER_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
