"""Data-only checks for the crossed voice span transfer corpus."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PEOPLE = {"Alice", "Bob", "Carol", "David"}


def rows():
    return json.loads((ROOT / "tools" / "voice_role_crossed.json").read_text(encoding="utf-8"))


def event_roles(prompt):
    statement, question = prompt.split(". ", 1)
    words = statement.split()
    assert len(words) == 6 and words[0] == "Today"
    assert words[2] == "gave" and words[4] == "a"
    giver, receiver = words[1], words[3]
    assert giver in PEOPLE and receiver in PEOPLE and giver != receiver
    asked = "giver" if question.startswith("Who gave ") else "receiver"
    assert question in ("Who gave the book?", "Who received the book?")
    return giver, receiver, asked


def test_each_question_answer_matches_the_named_role():
    for row in rows():
        giver, receiver, asked = event_roles(row["prompt"])
        expected = giver if asked == "giver" else receiver
        foil = receiver if asked == "giver" else giver
        assert row["answer"] == expected + "."
        assert row["foil"] == foil + "."


def test_role_reversals_are_present_for_every_pair_and_split():
    grouped = defaultdict(list)
    for row in rows():
        giver, receiver, _ = event_roles(row["prompt"])
        split = row["split"]
        unordered = tuple(sorted((giver, receiver)))
        grouped[(split, unordered)].append((giver, receiver))

    for (split, _), directions in grouped.items():
        assert len(directions) == 4
        assert set(directions) == {
            (directions[0][0], directions[0][1]),
            (directions[0][1], directions[0][0]),
        }
        questions = [r["prompt"].split(". ", 1)[1] for r in rows()
                     if r["split"] == split and tuple(sorted(event_roles(r["prompt"])[:2])) == _]
        assert Counter(questions) == {"Who gave the book?": 2, "Who received the book?": 2}


def test_locked_pair_ids_do_not_cross_train_and_heldout():
    by_pair = defaultdict(set)
    for row in rows():
        by_pair[row["pair"]].add(row["split"])
    assert all(len(splits) == 1 for splits in by_pair.values())
    train_people = {name for row in rows() if row["split"] == "train"
                    for name in event_roles(row["prompt"])[:2]}
    heldout_people = {name for row in rows() if row["split"] == "heldout"
                      for name in event_roles(row["prompt"])[:2]}
    train_pairs = {tuple(sorted(event_roles(r["prompt"])[:2])) for r in rows()
                   if r["split"] == "train"}
    heldout_pairs = {tuple(sorted(event_roles(r["prompt"])[:2])) for r in rows()
                     if r["split"] == "heldout"}
    assert train_people == heldout_people == PEOPLE
    assert train_pairs.isdisjoint(heldout_pairs)


def test_each_role_question_has_multiple_training_answers():
    answers_by_question = defaultdict(set)
    for row in rows():
        if row["split"] == "train":
            question = row["prompt"].split(". ", 1)[1]
            answers_by_question[question].add(row["answer"])
    assert answers_by_question == {
        "Who gave the book?": {"Alice.", "Bob.", "Carol.", "David."},
        "Who received the book?": {"Alice.", "Bob.", "Carol.", "David."},
    }


def test_training_question_alone_does_not_identify_the_answer_name():
    # Each question form must occur with every answer name, so a predictor
    # that sees only the question cannot get a nontrivial name association.
    answer_counts = defaultdict(Counter)
    for row in rows():
        if row["split"] == "train":
            question = row["prompt"].split(". ", 1)[1]
            answer_counts[question][row["answer"]] += 1
    expected = Counter({name + ".": 2 for name in PEOPLE})
    assert answer_counts["Who gave the book?"] == expected
    assert answer_counts["Who received the book?"] == expected


def test_questions_are_unique_within_generated_calibration_and_test_blocks():
    from tools.learn_voice_spans import corpus
    train,calibration,test=corpus(rows())
    assert len({p for p,a in train})==len(train)==32
    assert len(calibration)==2 and len(test)==16
    support={a for p,a in train}
    assert len(support)==4
    def names(p):
        return frozenset(a for a in support if a[:-1] in p)
    learned={names(p) for p,a in train}
    assert len(learned)==4 and all(len(pair)==2 for pair in learned)
    for group in calibration:
        assert len(set(group))==len(group)==8
        assert all(names(p)==names(q) and names(p) in learned for p,q in group)
    for size in ("single","long"):
        assert len({p for r in test for p in r[size]})==32
        for r in test:
            p,q=r[size]
            assert names(p)==names(q) and names(p) not in learned
            assert p.split(". ")[1]==q.split(". ")[1]
            assert r["answer"] in names(p)
            # The asked participant occupies the opposite end in each view.
            lead=" ".join(p.split()[1:3])+"."
            opposite=" ".join(q.split()[1:3])+"."
            assert lead!=opposite and r["answer"]==(lead,opposite)[r["role"]]
    for q in {p.split(". ")[1] for p,a in train}:
        assert Counter(a for p,a in train if p.endswith(q))==Counter({a:2 for a in support})

