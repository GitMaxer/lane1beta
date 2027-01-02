"""Independently recompute the nine studies and three prospective archives."""
import json
from ..verify import check
from . import (study, controls, transfer, replay, calibration, horizon, scoring,
               timing_score, discrimination_score)


def verify():
    for suite in (study, controls, transfer, replay, calibration, horizon, scoring,
                  timing_score, discrimination_score):
        name = suite.__name__.rsplit(".", 1)[-1]
        stored = json.loads((study.ROOT/(name+".json")).read_text(encoding="utf-8"))
        fresh = json.loads(json.dumps(suite.run(), allow_nan=False))
        check(fresh, stored, name)
        print(name, "OK", len(fresh["paired"]), "paired rows", flush=True)


if __name__ == "__main__":
    verify()
