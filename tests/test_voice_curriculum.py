from itertools import combinations

from tools import voice_curriculum as curriculum
from ziwago.cognition.language.experience import ActiveExperience


def _undirected(pair):
    return tuple(sorted(pair))


def test_offers_have_equal_budget_and_role_balance():
    offers = curriculum.OFFERS
    assert len(offers) == 3
    budgets = [len(edges) for edges in offers.values()]
    assert budgets == [3, 3, 3]
    for edges in offers.values():
        appearances = [name for edge in edges for name in edge]
        assert len(appearances) == len(set(appearances)) == 6


def test_new_pairs_are_disjoint_from_seed_and_every_offer():
    seed = {_undirected(edge) for edge in curriculum.RING}
    offers = [{_undirected(edge) for edge in batch} for batch in curriculum.OFFERS.values()]
    all_taught = seed | set().union(*offers)
    assert offers[0] <= seed  # equal-budget rehearsal
    assert not seed & (offers[1] | offers[2])
    assert offers[1] & offers[2] == {(1, 4)}

    held = list(curriculum.evaluation())
    assert {key for key, _ in held if key.startswith("novel_")} == {"novel_0", "novel_1"}
    assert len(held[0][1]) == len(held[1][1]) == 8
    possible = set(combinations(range(6), 2))
    pairs = {_undirected((curriculum.PEOPLE.index(a.split()[0]),
                          curriculum.PEOPLE.index(a.split()[-1].rstrip("."))))
             for key, rows in held if key.startswith("novel") for _, a in rows}
    assert possible - all_taught == pairs
    assert len(possible - all_taught) == 4
    assert not all_taught & (possible - all_taught)


def test_held_new_pairs_include_both_directions():
    groups = dict(curriculum.evaluation())
    orders = []
    for key in ("novel_0", "novel_1"):
        examples = groups[key]
        pairs = []
        for i in range(0, len(examples), 2):
            answers = [examples[i][1], examples[i + 1][1]]
            direct, = [a for a in answers if " gave it to " in a]
            giver, receiver = direct.removesuffix(".").split(" gave it to ")
            assert giver != receiver and f"{receiver} got it from {giver}." in answers
            pairs.append((giver, receiver))
        orders.append(pairs)
    assert orders[0] == [(b,a) for a,b in orders[1]]
    assert len(groups["old"]) == 12


def test_transfer_phrases_keep_giver_and_receiver_roles():
    canonical = curriculum.views(0, 1, "map")
    assert canonical[0][1] == "Alice gave it to Bob."
    assert canonical[1][1] == "Bob got it from Alice."

    inverse = curriculum.views(0, 1, "map", inverse=True)
    assert inverse[0][0].startswith("Today Bob received a map from Alice.")
    assert inverse[0][1] == "Alice gave it to Bob."
    assert inverse[1][1] == "Bob got it from Alice."

    variant = curriculum.views(0, 1, "map", variant=True)
    assert "Who handed over the map?" in variant[0][0]
    assert "Who got the map?" in variant[1][0]
    assert variant[0][1] == "Alice gave it to Bob."
    assert variant[1][1] == "Bob got it from Alice."


def test_challenge_is_held_out_by_full_prompt_and_unordered_lesson_pair():
    lesson_rows = list(curriculum.material("seed"))
    for key in curriculum.OFFERS:
        lesson_rows.extend(curriculum.material(key))
    taught_pairs = {_undirected(pair) for _, pair, _ in lesson_rows}
    taught_prompts = {prompt for _, _, views in lesson_rows for prompt, _ in views}

    evaluation_rows = list(curriculum.evaluation())
    evaluation_prompts = {prompt for _, rows in evaluation_rows for prompt, _ in rows}
    challenge_rows = list(curriculum.challenge())
    assert challenge_rows
    challenge_prompts = {prompt for _, rows in challenge_rows for prompt, _ in rows}
    challenge_pairs = set()
    for key, rows in challenge_rows:
        assert len(rows) == 8
        for i in range(0, len(rows), 2):
            pair_prompts = rows[i:i + 2]
            assert len(pair_prompts) == 2
            assert pair_prompts[0][0] != pair_prompts[1][0]
            for prompt, answer in pair_prompts:
                assert prompt not in taught_prompts
                assert prompt not in evaluation_prompts
                answer_names = [name for name in curriculum.PEOPLE if name in answer]
                assert len(answer_names) == 2
                assert answer_names[0] != answer_names[1]
            # Recover both identities from the paired answers independent of word order.
            first, second = (row[1] for row in pair_prompts)
            names = {name for name in curriculum.PEOPLE if name in first or name in second}
            assert len(names) == 2
            challenge_pairs.add(tuple(sorted(names)))

    assert challenge_prompts.isdisjoint(taught_prompts)
    assert challenge_prompts.isdisjoint(evaluation_prompts)
    assert challenge_pairs.isdisjoint(taught_pairs)
    assert len(challenge_pairs) == 4


def test_active_experience_selects_rank_gain_independent_of_batch_names():
    experience = ActiveExperience(vocabulary=list(range(6)))
    for i, edge in enumerate(curriculum.RING):
        experience.observe(f"seen-{i}", edge, observed=(True, True), committed=True)

    options = {
        "aaa_repeats": [(0, 3), (1, 4), (2, 5)],
        "zzz_rank_lift": [(0, 2), (3, 5), (1, 4)],
    }
    assert experience.propose(options) == "zzz_rank_lift"
    renamed = {"000_rank_lift": options["zzz_rank_lift"], "zzz_repeats": options["aaa_repeats"]}
    assert experience.propose(renamed) == "000_rank_lift"
