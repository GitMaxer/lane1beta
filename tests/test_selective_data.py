from collections import defaultdict

from tools.voice_selective_data import lexical_lessons, mixed, references
from tools.voice_crossed import additional, orders
from tools.voice_selective_data import independent


def _pairs(rows):
    return {frozenset(names) for _, names, _ in rows}


def _prompts(rows):
    return [prompt for _, events in rows for prompt, _ in events]


def test_independent_has_four_fresh_edges_both_orders_and_actions():
    (_, forward), (_, reverse) = independent()
    assert len(forward)==len(set(forward))==16
    assert reverse==forward[::-1]
    def people(answer):
        return frozenset(answer[:-1].split()[::4])
    actions=defaultdict(set)
    for prompt,answer in forward:
        actions[people(answer)].add(answer.split()[1])
    assert len(actions)==4
    assert all(v=={"lent","borrowed","gave","got"} for v in actions.values())
    known=_pairs(lexical_lessons()) | _pairs(references())
    known.update(people(a) for _,batch in mixed() for p,a in batch)
    known.update({frozenset(("Jack","Tom")),frozenset(("Rose","John"))})
    assert known.isdisjoint(actions)


def test_mixed_pairs_are_disjoint_from_both_teaching_partitions():
    reference_pairs = _pairs(list(references()))
    lesson_pairs = _pairs(list(lexical_lessons()))
    mixed_people_pairs = set()
    # Recover the two named participants from each response without depending
    # on whether the response uses lend or borrow wording.
    for _, events in mixed():
        for _, answer in events:
            words = answer.replace(".", "").split()
            left, right = words[0], words[-1]
            mixed_people_pairs.add(frozenset((left, right)))
    assert mixed_people_pairs.isdisjoint(reference_pairs)
    assert mixed_people_pairs.isdisjoint(lesson_pairs)


def test_lexical_lessons_match_both_roles_for_each_of_two_verbs():
    matched=defaultdict(set)
    for _, names, events in lexical_lessons():
        a,b=names
        outgoing,incoming=[answer for _,answer in events]
        if outgoing==f"{a} lent it to {b}.":
            assert incoming==f"{b} borrowed it from {a}."
            matched[names].add("loan")
        else:
            assert outgoing==f"{a} gave it to {b}."
            assert incoming==f"{b} got it from {a}."
            matched[names].add("transfer")
    assert len(matched)==16
    for pair,kinds in matched.items():
        assert pair[::-1] in matched
        assert kinds=={"transfer","loan"}


def test_mixed_has_two_orders_of_same_32_unique_prompts_in_blocks_of_16():
    blocks = dict(mixed())
    assert set(blocks) == {"forward_0", "reverse_0", "forward_1", "reverse_1"}
    for index in (0, 1):
        forward = _prompts([(f"forward_{index}", blocks[f"forward_{index}"])])
        reverse = _prompts([(f"reverse_{index}", blocks[f"reverse_{index}"])])
        assert len(forward) == len(reverse) == 16
        assert len(set(forward)) == 16
        assert reverse == list(reversed(forward))
    forward_all = _prompts([(key, blocks[key]) for key in ("forward_0", "forward_1")])
    assert len(forward_all) == 32
    assert len(set(forward_all)) == 32


def test_new_names_and_verb_are_not_predictive_of_lending_role():
    # Each participant occurs in both perspectives of both relations.
    roles = defaultdict(set)
    for _, names, events in lexical_lessons():
        for _, answer in events:
            words = answer.split()
            subject, verb, obj = words[0], words[1], words[-1].rstrip(".")
            roles[subject].add(verb)
        assert len(names) == 2
    assert len(roles)==10
    for values in roles.values():
        assert values == {"lent","borrowed","gave","got"}


def test_crossed_lessons_reverse_jack_rose_mention_order():
    position = orders()
    assert position["Jack"] is False
    assert position["Rose"] is True


def test_additional_balanced_sets_change_only_mention_order_and_avoid_test_pairs():
    same = list(additional(False))
    crossed = list(additional(True))
    assert same and len(same) == len(crossed)
    test_pairs = _pairs(list(references())) | {
        frozenset((answer.split()[0], answer.split()[-1].rstrip(".")))
        for _, events in mixed() for _, answer in events
    }
    for (sid, people, left), (cid, other_people, right) in zip(same, crossed, strict=True):
        assert sid.removeprefix("same_") == cid.removeprefix("cross_")
        assert people == other_people
        assert frozenset(people) not in test_pairs
        assert len(left) == len(right)
        for (question, answer), (crossed_question, crossed_answer) in zip(left, right, strict=True):
            premise, tail = question.split(".", 1)
            crossed_premise, crossed_tail = crossed_question.split(".", 1)
            assert tail == crossed_tail
            assert answer == crossed_answer
            assert premise.split()[0] == crossed_premise.split()[0]
            left_order = [word for word in premise.split() if word in people]
            right_order = [word for word in crossed_premise.split() if word in people]
            assert sorted(left_order) == sorted(people)
            assert right_order == left_order[::-1]
            for name in set(people).intersection({"Jack", "Rose"}):
                assert (left_order[0] == name) == orders()[name]
