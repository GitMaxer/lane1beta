import re

import pytest
import torch

from tools.voice_phase_transfer import calibrate, parallel, calibrate_width
from tools.voice_selective_data import lexical_lessons, mixed


class WordEncoder:
    """Synthetic word IDs with separate punctuation."""

    def __init__(self):
        self.ids = {}

    def __call__(self, text):
        words = re.findall(r"[A-Za-z]+|[^\w\s]", text)
        return [self.ids.setdefault(word.lower(), len(self.ids) + 1) for word in words]


def _phase(length=12):
    center = torch.zeros(length, 64, dtype=torch.float64)
    center[:, 0] = 1.0
    rms = torch.zeros(length, dtype=torch.float64)
    rms[0] = 0.1
    center[0, 0] = (1.0 - 0.1**2) ** 0.5
    # A valid existing span map; calibration appends two more maps.
    span_map = {"source": [100, None, 101, None, 102],
                "destination": [200, None, 201, None, 102], "slots": [1, 0]}
    return {"center": center, "rms": rms, "span_maps": [span_map]}


def test_calibrate_appends_two_paired_phases_and_preserves_known_transfer():
    encode = WordEncoder()
    phase = _phase()
    calibrated = calibrate(encode, phase)
    assert len(calibrated["span_maps"]) == len(phase["span_maps"]) + 2
    assert calibrated["span_maps"][0] == phase["span_maps"][0]
    assert len(list(parallel())) == 2

    from ziwago.cognition.language.role_alignment import transport_event

    for group in parallel():
        for source, alternate in group:
            source_ids, alternate_ids = encode(source), encode(alternate)
            assert transport_event(source_ids, calibrated["span_maps"],
                                   alignment=calibrated.get("alignment")) == source_ids
            assert transport_event(alternate_ids, calibrated["span_maps"],
                                   alignment=calibrated.get("alignment")) == source_ids
            question = encode("Who lent the brush?")
            assert transport_event(alternate_ids+question, calibrated["span_maps"],
                                   alignment=calibrated.get("alignment")) == source_ids+question
            unknown = encode("Tomorrow Zoe borrowed a comet from Max.")
            assert transport_event(unknown, calibrated["span_maps"],
                                   alignment=calibrated.get("alignment")) == unknown


def test_parallel_calibration_covers_both_tenses_without_train_test_pair_overlap():
    groups = list(parallel())
    assert len(groups) == 2
    assert {row[0].split()[0] for group in groups for row in group} == {"Today", "Yesterday"}
    for group in groups:
        assert len(group) == 4
        for premise, alternate in group:
            assert premise.split()[0] == alternate.split()[0]
            assert "lent" in premise and "borrowed" in alternate
            assert "?" not in premise + alternate

    calibration_pairs = {frozenset((a, b)) for group in groups
                         for premise, _ in group
                         for a, b in [re.findall(r"\b(?:Alice|Jack|Rose|Bob|Carol|David)\b", premise)]}
    training_pairs = {frozenset(names) for _, names, _ in lexical_lessons()}
    test_pairs = {frozenset((answer.split()[0], answer.split()[-1].rstrip(".")))
                  for _, events in mixed() for _, answer in events}
    assert len(calibration_pairs)==4 and calibration_pairs <= training_pairs
    assert calibration_pairs.isdisjoint({frozenset(("Jack","Tom")),frozenset(("Rose","John"))})
    assert calibration_pairs.isdisjoint(test_pairs)


def test_width_pools_only_the_object_and_preserves_people_and_question():
    from ziwago.cognition.language.role_alignment import transport_event, align_span_vectors
    encode = WordEncoder()
    phase = calibrate_width(encode, _phase())
    maps = phase["span_maps"]
    question = encode("Who borrowed the red flute?")
    alternate = encode("Yesterday Zoe borrowed a red flute from Max.")
    canonical = encode("Yesterday Max lent Zoe a red flute.")
    assert transport_event(alternate + question, maps) == canonical + question
    ids = canonical + question
    vectors = torch.eye(len(ids))
    out = align_span_vectors(ids, vectors, maps, phase["span_widths"])
    assert len(out) == len(ids) - 1
    assert torch.equal(out[:5], vectors[:5])
    assert torch.equal(out[6:], vectors[7:])
    assert out[5].nonzero().flatten().tolist() == [5, 6]
    unknown = encode("Yesterday Max sold Zoe a red flute.") + question
    assert align_span_vectors(unknown, vectors, maps, phase["span_widths"]) is vectors


def test_refresh_rebinds_only_onsets_and_rejects_damaged_evidence():
    from tools.voice_phase_refresh import recode
    from tools.mesh_voice import fingerprint
    x=torch.eye(14,512)
    eps=dict(x=x,hash=fingerprint(x),flags=[True]*14,targets=[list(range(7))]*2)
    basis={"axis":torch.eye(64)[1],"scale":torch.tensor(1.),"center":torch.zeros(64)}
    before=x.clone()
    observed=recode(eps,basis)
    assert torch.equal(before,x) and torch.equal(observed[:,:384],before[:,:384])
    assert (observed!=before).any(dim=1).nonzero().flatten().tolist()==[0,7]
    with pytest.raises(ValueError,match="Incomplete teaching"):
        recode(dict(eps,hash="bad"),basis)
    with pytest.raises(ValueError,match="Incomplete teaching"):
        recode(dict(eps,flags=[True]*13+[False]),basis)


def test_repeated_wrong_answer_is_never_stable_success():
    from tools.rescore_voice_surface import continuity
    row=dict(prompt="episode",gold=[1,2],ids=[1,3],exact=False)
    pair=[dict(row,group=g) for g in ("forward_0","reverse_0")]
    stats=continuity(pair)
    assert stats["first_both_correct"]==stats["same_wrong"]==1
    assert stats["both_correct"]==stats["one_correct"]==0
    with pytest.raises(ValueError,match="Missing state pair"):
        continuity(pair[:1])
