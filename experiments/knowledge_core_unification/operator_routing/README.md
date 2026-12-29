# RFC19 source-only compositional routing bridge

Research issue #72. See ../../relational_fiber/RFC19.md. Import actual
mirrored UKC KnowledgeCore + WitnessFabric with exact reviewed source
file SHA256 checked at construction. No duplicate identity registry
or native access. Independent input roles declared by trusted caller;
source witness claims are externally supplied and not authenticated.
Actual current Witness object references, current observed Cue
registrations, occurrence/role/revision/epoch and anchor digest pin
the input. Other participant roles not examined. Query/target lookup
is not called. Each declared INPUT role has its own explicit observed
occurrence and current witness inventory (up to 64 indexed witness IDs).
Contradicting active positive evidence for that input role/occurrence
refuses qualification, even when the caller supplied an agreeing pair.
Negative whole-relation and other-participant claims do not imply a
contradicting input identity. Different input occurrences may compose
as independently observed contextual inputs when the trusted observation
caller supplies that composition; their digest distinguishes each source
scope, not a proof of joint co-occurrence, learned fact or trace authority. Caller supplies trusted observed role-bound state and
tick; this is a measured-observation interface, not proof of physics.

Prediction receipt has immutable forecast and authority, execution
permission, trace authority all false. Resolve and close use exact
live object, owner/process/thread/task and current source. Any
historical dependency changes quarantine the session; no replay of
live authorizations. Recovery requires new current scope and fresh
router from frozen bank only, not reuse of stale learned credit.
Historical revalidation scans bounded prior receipt dependencies;
no claim of runtime speed or incremental O(1).

Test from repo root:
    E="$PWD/experiments"
    PYTHONPATH="$E/knowledge_core_unification/vendored_frontier:$E/knowledge_core_unification/core:$E/relational_fiber:$E/multidimensional_knowledge/fabric:$E/multidimensional_knowledge/fabric/integrated" \
      python -P -m unittest discover -s "$E/knowledge_core_unification/operator_routing" -p 'test_*.py' -v

Uses real receiver core with independent synthetic literal/entity
and geometric observation windows. Tests include source swap of the
other participant, exact current witness object, revocation during
issue and after prior credit, foreign owner thread, replay, mismatch,
group and cue refusal. Actual native FactSlotRegistry/ReadLease and
fact_trace_bank must still qualify a native trial independently;
this adapter never claims row/trace authority or actual SLL activity.
