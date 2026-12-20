import pytest

from ziwago.cognition.language.experience import ActiveExperience


def make_experience():
    return ActiveExperience(vocabulary=list(range(6)))


def test_observe_counts_only_new_successful_examples():
    experience = make_experience()
    assert experience.observe("ab", (0, 1), observed=(True, True), committed=True)
    assert not experience.observe("ab", (0, 1), observed=(True, True), committed=True)

    assert not experience.observe("missing", (1, 2), observed=(True, False), committed=True)
    assert not experience.observe("uncommitted", (2, 3), observed=(True, True), committed=False)
    stats = experience.stats()
    assert stats["completed"] == 1
    assert stats["attempted"] == 3
    assert stats["missing"]


def test_reused_key_cannot_change_pair():
    experience = make_experience()
    experience.observe("same", (0, 1), observed=(True, True), committed=True)
    with pytest.raises(ValueError):
        experience.observe("same", (0, 2), observed=(True, True), committed=True)


def test_propose_prefers_rank_gain_then_new_undirected_edges():
    experience = make_experience()
    # Existing C6 ring edges: AB, BC, CD, DE, EF, FA.
    ring = [(i,(i+1)%6) for i in range(6)]
    for i, pair in enumerate(ring):
        experience.observe(f"ring-{i}", pair, observed=(True, True), committed=True)

    options = {
        "repeat": [(0, 1), (2, 3), (4, 5)],
        "novel_bipartite": [(0, 3), (1, 4), (2, 5)],
        "rank_lift": [(0, 2), (3, 5), (1, 4)],
    }
    assert experience.propose(options) == "rank_lift"


def test_closing_rank_does_not_mean_all_edges_seen():
    experience = make_experience()
    # These three matchings span the C6 incidence rank while omitting edges.
    matchings = [
        [(0, 1), (2, 3), (4, 5)],
        [(0, 3), (1, 4), (2, 5)],
        [(0, 2), (3, 5), (1, 4)],
    ]
    for batch_i, batch in enumerate(matchings):
        for pair_i, pair in enumerate(batch):
            experience.observe(f"m{batch_i}-{pair_i}", pair, observed=(True, True), committed=True)

    stats = experience.stats()
    assert stats["rank"] == 6 and stats["nullity"] == 0
    assert stats["unseen_edges"] > 0
    assert experience.propose({"candidate": [(0, 4), (1, 5), (2, 3)]}) == "candidate"


def test_propose_handles_empty_and_fully_explored_space():
    experience = make_experience()
    assert experience.propose({}) is None
    # A two-identity vocabulary has one possible undirected edge.
    small = ActiveExperience(vocabulary=[0, 1])
    small.observe("only", (0, 1), observed=(True, True), committed=True)
    assert small.propose({"extra": [(0, 1)]}) is None


@pytest.mark.parametrize("options", [
    {"bad": [(0, 1), (1, 2)]},  # identity repeated within a batch
    {"bad": [(0, 1)], "other": [(0, 2), (1, 3)]},  # unequal exposures
    {"bad": [(0, 0), (1, 2)]},
    {"bad": [(0, 99), (1, 2)]},
    {"bad": [(0, 1, 2)]},
    {"": [(0, 1), (2, 3), (4, 5)]},
])
def test_propose_rejects_malformed_batches(options):
    with pytest.raises((TypeError, ValueError)):
        make_experience().propose(options)


def test_state_roundtrip_is_independent():
    original = make_experience()
    original.observe("ab", (0, 1), observed=(True, True), committed=True)
    original.observe("cd-missing", (2, 3), observed=(True, False), committed=True)
    restored = ActiveExperience.from_state(original.state_dict())
    assert restored.stats() == original.stats()

    restored.observe("ef", (4, 5), observed=(True, True), committed=True)
    assert restored.stats() != original.stats()
    assert original.stats()["completed"] == 1


def test_extended_preserves_receipts_and_adds_independent_identities():
    original = make_experience()
    original.observe("ab", (0, 1), observed=(True, True), committed=True)
    before = original.stats()
    expanded = original.extended([0, 1, 2, 3, 4, 5, 6, 7])

    assert expanded is not original
    assert expanded.vocabulary[:len(original.vocabulary)] == original.vocabulary
    assert expanded.vocabulary == tuple(range(8))
    assert expanded.contains("ab")
    assert expanded.stats()["completed"] == before["completed"]
    assert expanded.stats()["attempted"] == before["attempted"]
    assert expanded.stats()["rank"] == before["rank"]
    assert expanded.stats()["nullity"] == before["nullity"] + 2
    expanded.observe("new", (6, 7), observed=(True, True), committed=True)
    assert not original.contains("new")


@pytest.mark.parametrize("vocabulary", [
    [1, 0, 2, 3, 4, 5],  # reordered old identities
    [0, 1, 2, 3, 4],  # truncated prefix
    [0, 1, 2, 3, 4, 5, 5],  # duplicate
])
def test_extended_rejects_reordered_truncated_or_duplicate_vocabulary(vocabulary):
    with pytest.raises(ValueError):
        make_experience().extended(vocabulary)


def _full_rank_with_leaves(n=6):
    experience = ActiveExperience(list(range(n)))
    edges = [(0, 1), (1, 2), (2, 0)] + [(i, i - 3) for i in range(3, n)]
    for i, pair in enumerate(edges):
        experience.observe(f"support-{i}", pair, observed=(True, True), committed=True)
    return experience


def test_single_partner_reports_leaves_even_when_graph_has_full_rank():
    experience = _full_rank_with_leaves()
    assert experience.stats()["rank"] == 6
    assert experience.single_partner() == {3: 0, 4: 1, 5: 2}


def test_repeated_or_reversed_leaf_edges_do_not_create_new_partners():
    experience = _full_rank_with_leaves()
    experience.observe("repeat", (3, 0), observed=(True, True), committed=True)
    experience.observe("repeat-2", (1, 4), observed=(True, True), committed=True)
    assert experience.single_partner()[3] == 0
    assert experience.single_partner()[4] == 1


def test_diversify_requests_new_leaf_partner_and_ignores_extra_edges():
    experience = _full_rank_with_leaves()
    options = {
        "novel_leaf_contacts": [(1, 3), (0, 4), (2, 5)],
        "old_leaf_contacts": [(0, 3), (1, 4), (2, 5)],
    }
    key, requested = experience.diversify(options)
    assert key == "novel_leaf_contacts"
    assert requested == [(1, 3), (0, 4)]
    for i,pair in enumerate(requested):
        experience.observe(f"new-{i}",pair,observed=(True,True),committed=True)
    assert experience.single_partner()=={5: 2}
    assert experience.diversify(options) is None


def test_incomplete_observation_does_not_remove_single_partner_status():
    experience = _full_rank_with_leaves()
    experience.observe("partial-new", (3, 2), observed=(True, False), committed=True)
    assert experience.single_partner()[3] == 0
    assert experience.stats()["rank"] == 6
