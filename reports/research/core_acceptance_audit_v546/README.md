# V546 paired selected native core acceptance audit

14 existing non-research native test files (archive, CA3, eligibility, causal
memory, projectors, dwell/refractory continuation, hippocampus, episodic
responsibility, native generation, scalable synapse and segmented checkpoints),
same explicit source list across the research branch, exact pinned main and
initial cycle branch. The current research branch has **116 passed, 6 failed,
17 subtests passed**. All six failing test IDs exactly match the initial cycle
branch 2ee61ccc2afc24637a63376d80ec575642367882 (V548); no new failures in this
suite relative to the starting branch. Four of those IDs also fail pinned main
(V547). The other two branch failures (legacy recovery budget and scalable
synapse cooperation/reload) already existed before the current 10-hour cycle.

No default/native mutation was performed in this research cycle to conceal or
fix these results. Not an all-tests repository pass; 406 separate research
tests passed. The failures remain acceptance gates before any wider merge.

[Actual branch pytest](pytest.txt); [pinned main](../main_core_acceptance_v547/README.md);
[initial branch baseline](../initial_core_acceptance_v548/README.md).
