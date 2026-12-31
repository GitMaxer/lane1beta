"""Choose only the missing mate, deterministically, before any teacher or speech call."""
import argparse
import os
import sys
from pathlib import Path


# Keys are the initial exported runtime digests from run 52661662758.
# Values identify the arm missing for exactly that owner.
MISSING = {
    3709: {
        "0c734f618fe23f6c2ec0ae7f6da9244033a6f4cd9e71e490b3ea514b7a7b9394": "inverse",
        "999a5513726bc58dbf9d5aa356125fbf5ca3feeea914eba7de96429dd67982f8": "forward",
    },
    3719: {
        "1e8404f51fca4995d4a25b7e40b7b7330f402a6f36840350bc00c488cd387336": "inverse",
        "b668dd4343d5b97d620f465386233fbd83b8a241b2ab35a40da50d6e6356ab67": "forward",
    },
}


class Matched(Exception):
    pass


def main():
    import run
    from crossover import Panel

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=tuple(MISSING))
    args = cli.parse_args()

    def inspect(stage, **fields):
        if stage == "init":
            owner = fields["owner"]
            arm = MISSING[args.seed][owner]
            print("MATCH338", args.seed, owner, arm, flush=True)
            raise Matched(arm)
        if stage != "start":
            raise ValueError("unexpected calibration stage")

    try:
        # Same literal inputs for both directions. Exit via core.close() before training.
        with run.hook(run, "panel", Panel("forward")), run.hook(run, "emit", inspect):
            run.run(args.assets, args.seed, "forward")
    except Matched as match:
        # Start the original, unchanged experiment in a clean process on the same host.
        os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name("crossover.py")),
                                  "--assets", str(args.assets), "--seed", str(args.seed),
                                  "--mode", match.args[0]])
    raise RuntimeError("no initial match")


if __name__ == "__main__":
    main()
