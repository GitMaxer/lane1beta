from pathlib import Path

import pytest

from tools import audit_voice_role_exchange as audit_exchange
from tools import rescore_voice_exchange


def _row(event="Ada gave Bob a book", question="Who gave it?", target="Ada", condition="c", coverage=True):
    return {"prompt": f"{event}. {question}", "condition": condition,
            "coverage": coverage, "target": target}


def test_pairs_returns_both_directions_for_valid_distinct_roles():
    rows = [_row(question="Who gave it?", target="Ada"),
            _row(question="Who received it?", target="Bob")]

    actual = list(audit_exchange.pairs(rows))

    assert actual == [(rows[0], rows[1]), (rows[1], rows[0])]


@pytest.mark.parametrize(
    "rows,message",
    [
        ([_row(coverage=False)], "Unknown event or missing event support"),
        ([_row()], "Not a pair of questions"),
        ([_row(target="Ada"), _row(question="Who received it?", target="Ada")],
         "Expected distinct roles"),
    ],
)
def test_pairs_rejects_incomplete_or_invalid_pairs(rows, message):
    with pytest.raises(ValueError, match=message):
        list(audit_exchange.pairs(rows))


def test_audit_surfaces_stream_read_error(monkeypatch, tmp_path):
    def fail_load(*args, **kwargs):
        raise OSError("stream unavailable")

    monkeypatch.setattr(audit_exchange, "load", fail_load)

    with pytest.raises(OSError, match="stream unavailable"):
        audit_exchange.audit(tmp_path, 42)


def test_rescore_surfaces_exchange_read_error(monkeypatch, tmp_path):
    def fail_load(*args, **kwargs):
        raise OSError("exchange unavailable")

    monkeypatch.setattr(rescore_voice_exchange, "load", fail_load)

    with pytest.raises(OSError, match="exchange unavailable"):
        rescore_voice_exchange.rescore(tmp_path)


def _observation(seed, group, side):
    prompt = f"Event {group} happened. Question {side}?"
    source_id = 100 + side
    target = source_id
    blocks = {name: {"logits": [0.0, 0.0], "norm": 1.0}
              for name in ("current", "history", "transition", "population", "rate")}
    blocks["transition"]["logits"][side] = 1.0
    return {"stage": "onset", "arm": "base", "seed": seed, "prompt": prompt, "condition": "matched", "target": target,
            "ids": [source_id], "onset_ticks": 1,
            "address": {"ids": [100, 101], "blocks": blocks}}


def _exchange_rows(seed, observations):
    rows = []
    for group in range(16):
        left, right = observations[group * 2:group * 2 + 2]
        for receiver, donor in ((left, right), (right, left)):
            variants = {}
            for name in ("original", "population", "direction", "afferent_history",
                         "transition", "sensory", "rate", "all"):
                row = donor if name in ("transition", "sensory", "all") else receiver
                variants[name] = dict(scores=row["address"]["blocks"]["transition"]["logits"],
                                      winner=row["ids"][0])
            rows.append({
                "stage": "exchange",
                "seed": seed,
                "receiver": receiver["prompt"], "donor": donor["prompt"],
                "prompt": receiver["prompt"],
                "source_id": receiver["ids"][0], "donor_id": donor["ids"][0],
                "source_target": receiver["target"], "donor_target": donor["target"],
                "ticks": [receiver["onset_ticks"], donor["onset_ticks"]],
                "vocabulary": receiver["address"]["ids"], "variants": variants,
            })
    return rows


def test_rescore_accepts_complete_mocked_exchange_stream(monkeypatch, tmp_path):
    streams = {}
    for seed in (42, 43):
        observations = [_observation(seed, group, side)
                        for group in range(16) for side in (0, 1)]
        streams[f"live{seed}_r1"] = observations
        streams[f"exchange:{seed}"] = _exchange_rows(seed, observations)
    streams["exchange"] = streams["exchange:42"] + streams["exchange:43"]

    def fake_load(folder, name):
        return streams[name]

    monkeypatch.setattr(rescore_voice_exchange, "load", fake_load)

    summary = rescore_voice_exchange.rescore(Path(tmp_path))

    assert summary["42"]["n"] == 32
    assert summary["43"]["n"] == 32
    assert summary["combined"]["n"] == 64
    assert summary["combined"]["variants"]["all"]["changed"] == 64
    assert summary["combined"]["variants"]["transition"]["donor"]["both_correct"] == 64
    assert summary["combined"]["variants"]["direction"]["changed"] == 0
    streams["exchange"][0]["variants"]["all"]["winner"] = 100
    with pytest.raises(ValueError, match="Counterfactual mismatch"):
        rescore_voice_exchange.rescore(tmp_path)
