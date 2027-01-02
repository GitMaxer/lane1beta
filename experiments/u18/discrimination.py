"""New blocks after the observed failures of the first prospective panel."""
import json
from .prospective import run as generate
from .study import ROOT

SEEDS = range(18600, 18632)
METHODS = ("uniform", "paced", "learned", "uniform_targeted", "paced_targeted",
           "learned_targeted", "delayed_targeted")


def run():
    return generate(SEEDS, METHODS)


if __name__ == "__main__":
    data = run()
    # Split the archive by complete, paired blocks for inspection and replay.
    for i in range(4):
        subset = dict(setups=data["setups"][8*i:8*(i+1)], paired=data["paired"][56*i:56*(i+1)])
        encoded = json.dumps(subset, allow_nan=False, separators=(",", ":"))
        with (ROOT/f"diagnostic_{i}.json").open("x", encoding="utf-8", newline="\n") as f:
            f.write(encoded+"\n")
        print(len(subset["paired"]), "prospective runs sealed", len(encoded), "bytes")
