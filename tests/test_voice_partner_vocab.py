from collections import Counter

from tools.voice_partner_vocab import (NAMES, LESSON_EDGES, EVAL_EDGES,
                                       LESSON_OBJECTS, EVAL_OBJECTS, lessons, evaluation)


def test_partitions_and_atomic_people():
    taught = list(lessons())
    assert len(taught) == 16
    taught_edges = {frozenset(pair) for _, pair, _ in taught}
    eval_edges = {frozenset((NAMES[a], NAMES[b])) for a, b in EVAL_EDGES}
    assert taught_edges.isdisjoint(eval_edges)
    assert len(taught_edges) == 8
    assert len({uid for uid, _, _ in taught}) == 16
    assert all(len(people) == 2 and len(set(people)) == 2 for _, people, _ in taught)
    assert {"Peter", "Jane"} <= {p for _, people, _ in taught for p in people}


def test_direction_and_surface_balance():
    rows = [pair for _, _, pairs in lessons() for pair in pairs]
    words = Counter(w.lower().strip("?.") for q, a in rows for w in q.split())
    assert sum(" lent " in q or " borrowed " in q for q, _ in rows) == 16
    assert sum(" gave " in q or " received " in q for q, _ in rows) == 16
    assert sum("Who lent " in q for q, _ in rows) == 8
    assert sum("Who borrowed " in q for q, _ in rows) == 8
    assert sum("Who gave " in q for q, _ in rows) == 8
    assert sum("Who received " in q for q, _ in rows) == 8
    assert set(LESSON_OBJECTS) <= set(words)
    for who in ("Peter","Jane"):
        assert Counter(a.split()[1] for _,a in rows if a.split()[0]==who)=={
            "gave":2,"got":2,"lent":2,"borrowed":2}
        assert sum(q.split()[1]==who for q,a in rows)==8
    assert {"Today", "Yesterday"} <= {q.split()[0] for q, _ in rows}


def test_evaluation_groups_are_balanced_and_reverse():
    groups = dict(evaluation())
    assert set(groups) == {"forward_0", "reverse_0"}
    assert len(groups["forward_0"]) == len(groups["reverse_0"]) == 16
    assert groups["reverse_0"] == list(reversed(groups["forward_0"]))
    taught_text = {text.lower() for _, _, pairs in lessons() for q, a in pairs for text in (q, a)}
    eval_text = [q.lower() for q, _ in groups["forward_0"]]
    assert len(set(eval_text)) == 16
    assert not any(any(noun in question.split() for question in eval_text)
                   for noun in LESSON_OBJECTS)
    assert set(EVAL_OBJECTS) == {q.split()[-1].rstrip("?") for q in eval_text}
    for a,b in EVAL_EDGES:
        assert sorted(answer.split()[1] for _,answer in groups["forward_0"]
                      if set(answer[:-1].split()[::4])=={NAMES[a],NAMES[b]})==["borrowed","gave","got","lent"]
    assert not any(q.lower() in taught_text for q, _ in groups["forward_0"])
