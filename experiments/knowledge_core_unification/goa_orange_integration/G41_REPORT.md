# G41 – direct observed target reconciliation, not automatic correction

GOA caller may explicitly request independent target HKB packets after
conditional partial transport. Exact current path qualification runs
before any target read; then read the supplied typed scope/context/time/
predicate/role packets. Preserve the directly observed target Point
(with its own receipt) separately from conditional transport. Compare
only the supported target overlap and caller-declared bound; missing/
wrong anchor refuses direct observation, conflicting/unknown data remains
unobserved. Direct current observation does not become false just because
a previously inferred path is stale or no known output direction exists.
No model repair, HKB write or native grant from a discrepancy.

24 actual controlled HKB panels,288 direct target observations:
clean aligned/mixed144/144 within declared conditional bound;
orthogonal72/72 direct observation succeeds despite no known transported
direction; wrong-source aligned72/72 direct observation disagrees with
declared bound, despite qualified current path. Dependent map support
revocation leaves all288/288 direct observations exactly unchanged.
Same12 additional HKB queries per panel; full path+audit144 reads, direct
target-only strongly cheaper when available. This is an explicit
reconciliation API for future additional reading, not automatic inference
or source-authenticity certification.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_transport_observation_audit
