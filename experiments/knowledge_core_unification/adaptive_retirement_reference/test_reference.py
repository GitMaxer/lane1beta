import pytest
from adaptive import alternatives, choose, margins

def test_an_old_success_cannot_hide_a_lost_stop():
    fit = {"checks": [
        {"source": "first", "key": "x", "position": 0, "installed": 1.},
        {"source": "last", "key": "x", "position": 0, "installed": .8},
        {"source": "last", "key": "x", "position": 1, "installed": -.3}]}
    assert margins(fit) == {"x": -.3}
    fit["checks"].pop()
    with pytest.raises(ValueError):
        margins(fit)

def test_selective_retirement_requires_improvement_and_preserves_every_other_pair():
    full = {"a": -.15, "b": .05, "c": .9}
    options = alternatives({"a": 3, "b": 2, "c": 2}, full, {"a": .72, "b": .01, "c": 1.})
    assert options == {"history": {}, "trim": {"a": 1}, "refresh": {"a": 2}}
    readings = dict(history=full, trim=dict(full, a=.7), refresh=dict(full, a=1.))
    assert choose(options, readings)[0] == "trim"
    readings["trim"]["b"] = 0.
    assert choose(options, readings)[0] == "refresh"
    readings["refresh"]["a"] = -.01
    assert choose(options, readings)[0] == "history"
    with pytest.raises(ValueError):
        alternatives({"a": 1}, {"a": .01}, {"a": float("nan")})
