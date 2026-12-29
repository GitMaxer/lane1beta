"""Position-two teacher ablation in an isolated 03.3.5 episode process."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from tools.probes import frontier_episode_native as capture
from tools.probes import frontier_terminal as condition
from tools.probes.frontier_geometry_native import hook, require


def run(root, seed):
    original_teach, emit = capture.teach, capture.emit

    def teach(core, wave, labels, encode, pause):
        # The original teaching wrapper constructs the two-phase input first.
        # Intercept that delivered query, with no inspection of the teacher ID.
        components = core._language_token_components
        counts, missing = [0]*3, [0]*3

        def deliver(q_vec, prefix, pos, *args, **kwargs):
            q = condition.training_query(q_vec, pause, pos)
            require(torch.isclose(q.norm(), q_vec.norm(), atol=1e-7, rtol=2e-6).item(), "terminal norm")
            counts[pos] += 1
            result = components(q, prefix, pos, *args, **kwargs)
            missing[pos] += int(core.spiking_language_loop.last_mesh_winner_count == 0)
            return result

        with hook(core, "_language_token_components", deliver):
            original_teach(core, wave, labels, encode, pause)
        require(counts == [18, 18, 9], "changed teaching schedule")
        emit("phase", wave=wave, delivered=counts, missing=missing)

    def report(stage, **fields):
        if stage == "start":
            fields["study"] = "terminal"
        emit(stage, **fields)

    # Reuse the frozen capture, including all state and clock guards. Run
    # these substitutions in one dedicated process, restoring on any exit.
    with ExitStack() as stack:
        for name, value in (("teach", teach), ("emit", report), ("blocks", condition.blocks),
                            ("SIZE", condition.SIZE), ("ARMS", condition.ARMS)):
            stack.enter_context(hook(capture, name, value))
        capture.run(root, seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=capture.SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
