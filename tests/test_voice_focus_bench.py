from tools.voice_focus_bench import evaluation, paired_roles
from tools.voice_partner_length import NAMES, STUDY, TRANSFER, lessons


def test_focus_bench_has_two_orderings_of_sixteen_unseen_examples():
    groups = list(evaluation())
    assert len(groups) == 2
    name, rows = groups[0]
    assert name == "forward_0"
    assert len(rows) == 16
    assert all(isinstance(row, tuple) and len(row) == 2 for row in rows)

    reverse = list(reversed(rows))
    assert groups[1] == ("reverse_0", reverse)
    # Each scene contributes both question foci in both grammatical voices.
    by_scene = {}
    for prompt, answer in rows:
        assert prompt not in by_scene.setdefault(prompt.split(" Who ")[0], {})
        by_scene[prompt.split(" Who ")[0]][prompt] = answer
    assert len(by_scene) == 8
    for prompts in by_scene.values():
        assert len(prompts) == 2
        assert sum(" Who sent " in p for p in prompts) == 1
        assert sum(" Who received " in p for p in prompts) == 1

    assert rows != reverse


def test_focus_scenes_are_unseen_and_balance_voice_and_focus():
    _, rows = next(evaluation())
    trained_prompts = {prompt for _, _, batch in lessons() for prompt, _ in batch}
    assert trained_prompts.isdisjoint(prompt for prompt, _ in rows)

    pairs = {frozenset((NAMES[a],NAMES[b])) for a,b in STUDY + TRANSFER}
    edges = set()
    for prompt, _ in rows:
        stem = prompt.split(" Who ")[0]
        names = [name for name in NAMES if name in stem]
        assert len(names) == 2
        edges.add(frozenset(names))
        assert (" was sent a " in stem) or (" sent " in stem)
    assert len(edges) == 4
    assert edges.isdisjoint(pairs)

    for edge in edges:
        scene_rows = [(p, a) for p, a in rows if all(n in p for n in edge)]
        assert len(scene_rows) == 4
        assert sum(" was sent a " in p for p, _ in scene_rows) == 2
        assert sum(" Who sent " in p for p, _ in scene_rows) == 2


def test_expected_meaning_tracks_question_focus_for_each_scene():
    for event in paired_roles().values():
        assert set(event) == {"sent", "received", "sent_passive", "received_passive"}
        assert event["sent"][1] == event["sent_passive"][1]
        assert event["received"][1] == event["received_passive"][1]
        assert event["sent"][0] != event["sent_passive"][0]
        for sent_key, received_key in (("sent", "received"),
                                       ("sent_passive", "received_passive")):
            sent_prompt, sent_answer = event[sent_key]
            received_prompt, received_answer = event[received_key]
            assert " Who sent " in sent_prompt
            assert " Who received " in received_prompt
            assert sent_answer.split()[0] != received_answer.split()[0]
            assert sent_answer.split()[0] in sent_prompt
            assert received_answer.split()[0] in received_prompt
