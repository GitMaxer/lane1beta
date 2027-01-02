"""Verify every frozen block before evaluating the discrimination experiment."""
from hashlib import sha256
import json
from ..verify import check
from .prospective import CASES
from .discrimination import METHODS, SEEDS, run as forecast
from .study import ROOT, save
from .scoring import evaluate

PINS = (
    "e14078e0452446ec5b3f8f69def7b16d0144cc0fd0e27184a587a5d6ac7c43f9",
    "ea5b2988e78768a693768c11e63f1310cdd0f2b724a474d25ef6a2a81364f4e9",
    "5ad3aee918bf5a6720bb303905fc0ae2efc4c936b77465646dd97d9b90ffa31e",
    "ae4cd118b03ef5c603b041bc581d3a8799fe8eb6364e45f25f9a2313f003b489",
)


def run():
    frozen = dict(setups=[], paired=[])
    for i, pin in enumerate(PINS):
        data = (ROOT/f"diagnostic_{i}.json").read_bytes()
        if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError("unexpected forecast file")
        subset = json.loads(data)
        for k in frozen:
            frozen[k].extend(subset[k])
    check(json.loads(json.dumps(forecast(), allow_nan=False)), frozen, "diagnostic")
    return dict(pins=PINS, **evaluate(frozen, METHODS, CASES, SEEDS, "learned_targeted"))


if __name__ == "__main__":
    save("diagnostic_score", run())
