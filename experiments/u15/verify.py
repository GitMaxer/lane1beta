"""Fresh computation of all five U15 studies, including every saved refusal."""
import argparse
import json
from pathlib import Path
from ..verify import check
from . import study, drift, confirmation, promotion, spatial
from .worlds import train

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u15"


def verify(volcano=None, quakes=None):
    if (volcano is None) != (quakes is None):
        raise ValueError("supply both pinned files")
    history = train()
    for name, run in (("study", lambda: study.run(history)),
                      ("promotion", lambda: promotion.run(history)),
                      ("drift", drift.run),
                      ("confirmation", confirmation.run),
                      ("spatial", lambda: spatial.run(volcano, quakes))):
        if name == "spatial" and volcano is None:
            print("spatial SKIPPED (supply --volcano and --quakes)")
            continue
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        actual = json.loads(json.dumps(run(), allow_nan=False))
        check(actual, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--volcano", type=Path)
    parser.add_argument("--quakes", type=Path)
    verify(**vars(parser.parse_args()))
