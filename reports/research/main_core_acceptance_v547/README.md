# V547 exact pinned-main native baseline audit

Exact main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f, zero tracked changes.
Same 14 native test files as V546. Actual result: **118 passed, 4 failed,
17 subtests passed**. Four refractory-continuation tests fail both main and
the starting/current research branch. Do not equate research tests passing
with whole repository acceptance.

[Actual main pytest](pytest.txt); [comparison](../core_acceptance_audit_v546/README.md).
