# Frontier 03.3.1 · Sparse event geometry

[Results and decision](RESULTS.md) · [Measured panels](MEASUREMENTS.md) · [Methods](METHODS.md) · [Raw outputs](decisions.csv)

Research draft on top of 03.2 (b8c54fa98c9e4f2badfa46558b828b97c7977809).
Native runtime pinned to 7a30b5f6a17fd754ae465d53cf2972f32e7eccf7 for
comparability. No runtime, master, private data, persistent weights or GPU changes.

## Locked study

Use one fresh Flat 4x256 per seed (1885 and 1886) on separate isolated Linux
CPU runners with one Torch thread and monitored 3.5 GiB RSS / 1650 s limits.
Use verified public BPE, coincidence speech, 50,257 outputs and the original
03.1 free-route capture, including event receipts, projection parity and rollback.
Three 12-presentation lexical A waves in the original order. Evaluate eight A
controls before, after and again under bound. Require 8/8 post-A and a new
held-out hit. Retain all data for unqualified seeds as exploratory only.

Same 24 controlled English prompts per arm and seed. Four entity pairs, two
foci, three views (base, exchanged properties, reordered clauses). New objects
and names are outside lexical A but partially seen in 03.2 evaluations. No
relational training. Native greedy generation has two decisions including EOS.
Record the raw response and physical time, absence of events, ranks, pair
distances and opposing margins. Two repeats per arm. Fixed interventions:

* stock runs the original aggregation.
* query adds only the final question trace for the supported frame, including
  single-pole cases. This expands 03.2 coverage, so compare to this matched arm.
* bound adds a sparse event term to query. A controlled two-clause scaffold
  supplies role boundaries. The first differing word is the key. Use unit
  native BPE traces for the key and the whole clause. Question words address
  the key by cosine (floor .80, gap > .05). Require one unique winning row.
  Use half the selected minus other whole-clause trace. No singleton property
  vector, answer ID, candidate mask, score or teacher data enter the adapter.
* crossed reverses the binding while keeping the same question and clauses.
  Ambiguity reduces both interventions to query. Unsupported input stays native.

Every term uses the frozen 03.2 tangent projection at gain .25. Norm is
preserved. Total residual norm is bounded by .50. Interventions occur after
native CA3 selection and preparation, at the actual decoder query. Check
upstream equality, actual delivered vector, inactive parity and owner identity.

## Endpoints

Primary behavioral outcome is exact free answer plus EOS over all 24 cases.
Report gains and losses against stock, query and crossed, complete six-case
families, matched paraphrase vs assignment separation, focus collisions,
opposing margins and missingness. Further qualification requires both seeds
to acquire A, retain all A, preserve every correct stock and query answer,
increase exact count over all three controls, have 24/24 real first events,
and complete at least one full family on each seed. No install authority.

Secondary endpoint measures event indexing using actual frozen codes offline.
For each of four subsets of three entity pairs, assign each pair to an axis
of two synthetic worlds with identical pair counts but opposite triple parity.
Store references from base, probe with base, para, swap. Twenty-four lookups
per subset and view. Minimum cosine across two known roles >= .50, winner
gap > .05. A zero direction or absent event makes its comparison unavailable.
Count missing, weak, ambiguous, wrong and correct separately. Each cell has
96 correlated lookups reusing six or eight observations. The constructed
worlds and supplied identities are diagnostics only. No lookup is fed to SLL.
This does not test automatic extraction, persistent consolidation or language
understanding. A complete audit or a green job is not a qualification pass.

Run contracts with python -m unittest discover -s tests -p test_frontier_sparse_events.py.
Run the isolated CI workflow frontier0331-native.yml. Do not use the master.
