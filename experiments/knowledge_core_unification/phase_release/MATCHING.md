# Initial-state amendment

The original crossover passed the seed and axis checks but failed the exported
initial runtime digest check on 3709 and 3719. All original results remain in
cross_runs.json and receipts. The unmatched summaries will be shown separately.
The original 3701 pair matched. Its 5/16 joint successes already rule out
the registered robust-length criterion. No threshold or training changes.

For each unmatched seed start one additional owner. Use only its initial
digest to decide the missing arm according to match_initial.py. Reject unknown
digests. Restart the unchanged crossover.py before training and independently
check the resulting init against the original mate. Retain all failures.
The matched comparison must have the same seed, exported init, sensory axes,
labels, teaching tasks and source witnesses. Use all registered tests.

The primary comparisons live vs stock and sham use identical restored owners.
The legacy benchmark uses separately trained owners and is reported as a
descriptive reference with initial digest agreement explicitly recorded.
No inference about the cause of the digest mismatch is assumed.
