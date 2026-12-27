"""CPU paired native transaction fixture, no real checkpoint or GPU.

From repository root use PYTHONPATH=$PWD:$PWD/tests. Compare stdout bytes
between pinned baseline and candidate under the same software environment.
"""
import json
import random


def main():
    import numpy as np
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.organism.integrated import IntegrationConfig

    torch.set_num_threads(2)
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=2, replay_capacity=3))
    core.learning_enabled = False
    core.life.training_active = False
    rows = []
    for i in range(6):
        core.life.tick(core, torch.eye(64)[i], route_lock_ids=[0, 1])
        rows.append(("physical", i, data_sha256(core.export_runtime_state())))
        branch = core.export_language_dynamic_state(include_synapse_matrices=True)
        core.life.tick(core, torch.eye(64)[i + 1], route_lock_ids=[0, 1])
        random.random()
        torch.rand(4)
        np.random.standard_normal(3)
        core.load_language_dynamic_state(branch)
        rows.append(("restored", i, data_sha256(core.export_runtime_state())))
        rows.append(("rng", i, data_sha256([random.random(), torch.rand(3),
                                            torch.from_numpy(np.random.standard_normal(4))])))
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
