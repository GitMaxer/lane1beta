from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tools import mesh_voice, voice_active
from tools import voice_lesson
from ziwago.cognition.language.experience import ActiveExperience
from ziwago.cognition.language.local_projector import LocalProjector


IDS = [11, 12, 50256]


def _base():
    journal = ActiveExperience(IDS[:2])
    return {"ids": list(IDS), "W": torch.zeros((2, 3)),
            "experience": journal.state_dict()}


def _episodes():
    xs = [torch.tensor([1., 0.]), torch.tensor([0., 1.]),
          torch.tensor([1., 1.]), torch.tensor([1., -1.])]
    targets = [[11, 50256], [12, 50256]]
    x = torch.stack(xs)
    return [dict(uid="event-1", pair=IDS[:2], targets=targets,
                 flags=[True] * 4, observed=[True, True], x=x,
                 hash=mesh_voice.fingerprint(x))]


def test_learn_updates_only_detached_result():
    base = _base()
    before = deepcopy(base)
    result, old_stats, new_stats = voice_active.learn(base, _episodes())
    assert torch.equal(base["W"], before["W"])
    assert base["experience"] == before["experience"]
    assert not torch.equal(result["W"], base["W"])
    assert old_stats["completed"] == 0
    assert new_stats["completed"] == 1


@pytest.mark.parametrize("mutation", ["flags", "observed"])
def test_invalid_receipt_fails_without_mutating_base(mutation):
    base = _base()
    before = deepcopy(base)
    episodes = _episodes()
    if mutation == "flags":
        episodes[0]["flags"] = [True]
    else:
        episodes[0]["observed"] = [False, True]
    with pytest.raises(ValueError):
        voice_active.learn(base, episodes)
    assert torch.equal(base["W"], before["W"])
    assert base["experience"] == before["experience"]


def test_honest_partial_episode_with_unequal_perspective_lengths_does_not_move_w():
    base, _, _ = voice_active.learn(_base(), _episodes())
    before = base["W"].clone()
    x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    episode = dict(uid="partial", pair=IDS[:2], targets=[[11], [12, 50256]],
                   flags=[True, True, False], observed=[True, False], x=x,
                   hash=mesh_voice.fingerprint(x))
    result, _, after = voice_active.learn(base, [episode])
    assert torch.equal(result["W"], before)
    assert after["completed"] == 1 and after["attempted"] == 2
    for k in ("counts","gram","cross"):
        assert torch.equal(result["statistics"][k],base["statistics"][k])


def test_mesh_fit_rejects_experience_base_before_touching_core():
    core = SimpleNamespace()
    with pytest.raises(ValueError, match="paired"):
        mesh_voice.fit(core, {}, [("prompt", "answer")], {"experience": {}, "statistics": {}})


def test_failure_after_first_episode_leaves_source_unchanged():
    base = _base()
    before = deepcopy(base)
    episodes = _episodes() + [dict(uid="bad", pair=IDS[:2], targets=[[11], [12]],
                                   flags=[True], observed=[True, True],
                                   x=torch.ones((2, 2)), hash="incorrect")]
    with pytest.raises(ValueError):
        voice_active.learn(base, episodes)
    assert torch.equal(base["W"], before["W"])
    assert base["experience"] == before["experience"]


def test_event_tape_tracks_positions_without_reusing_stale_features():
    tape = voice_active.EventTape()
    loop = SimpleNamespace(last_features=torch.tensor([1., 2.]), last_spike_nonzero=True)
    tape.begin(loop, 11)
    assert tape.observe(loop, 11)
    tape.begin(loop, 12)
    tape.begin(loop, 11)
    assert tape.observe(loop, 11)
    assert tape.flags == [True, False, True]
    assert torch.equal(tape.features[1], torch.zeros_like(loop.last_features))
    assert all(isinstance(x, torch.Tensor) for x in tape.features)


def test_choose_uses_journal_rank_and_filters_unrequested_lessons():
    class Journal:
        def gains(self, options):
            return {"offer": (1, 2)}

        def propose(self, options):
            return "offer"

    options = {"offer": [(11, 12)], "ignored": [(11, 13)]}
    assert voice_lesson.choose(Journal(), options) == ("offer", "rank", [(11, 12)])


def test_fetch_returns_both_requested_pair_orientations_only():
    source = {"offers": {"offer": [{
        "pair": ["A", "B"],
        "lessons": [
            {"uid": "ab", "people": ["A", "B"], "views": [["q1", "a1"], ["q2", "a2"]]},
            {"uid": "ba", "people": ["B", "A"], "views": [["q3", "a3"], ["q4", "a4"]]},
        ],
    }, {
        "pair": ["A", "C"],
        "lessons": [{"uid": "ac", "people": ["A", "C"], "views": [["q", "a"], ["q2", "a2"]]}],
    }]}}

    class Journal:
        def contains(self, uid):
            return False

    encode = {"A": 11, "B": 12, "C": 13}.__getitem__
    lessons = voice_lesson.fetch(source, "offer", [(11, 12)], encode, Journal())
    assert [row[0] for row in lessons] == ["ab", "ba"]
    assert [row[1] for row in lessons] == [["A", "B"], ["B", "A"]]
    core = SimpleNamespace(encode_text=lambda x: [{"A":11,"B":12,"a1":11,"a2":12}[x]],
                           eos_token_id=50256)
    event=dict(uid="ab",targets=[[11,50256],[12,50256]],pair=[11,12],
               views=[("q1","a1"),("q2","a2")])
    voice_active.verify_lesson(core,event,lessons[0])
    with pytest.raises(ValueError,match="Unverified"):
        voice_active.verify_lesson(core,dict(event,views=list(reversed(event["views"]))),lessons[0])


def test_fetch_rejects_missing_orientation_and_duplicate_uids():
    class Journal:
        def contains(self, uid):
            return False

    encode = {"A": 11, "B": 12}.__getitem__
    one_direction = {"offers": {"offer": [{"pair": ["A", "B"], "lessons": [
        {"uid": "ab", "people": ["A", "B"], "views": [["q1", "a1"], ["q2", "a2"]]},
    ]}]}}
    with pytest.raises(ValueError, match="requested direction"):
        voice_lesson.fetch(one_direction, "offer", [(11, 12)], encode, Journal())

    duplicate_uid = {"offers": {"offer": [{"pair": ["A", "B"], "lessons": [
        {"uid": "same", "people": ["A", "B"], "views": [["q1", "a1"], ["q2", "a2"]]},
        {"uid": "same", "people": ["B", "A"], "views": [["q3", "a3"], ["q4", "a4"]]},
    ]}]}}
    with pytest.raises(ValueError, match="Lesson ID"):
        voice_lesson.fetch(duplicate_uid, "offer", [(11, 12)], encode, Journal())
