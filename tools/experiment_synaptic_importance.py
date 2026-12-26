"""Small synthetic delayed associations through native Cortex, Mesh and Coincidence SLL."""
import json

import torch

from tools.probes.synaptic_importance import presentation, probe_synaptic_importance, summarize
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE


TOKENS = [101, 102, 103, 104]
LABELS = [103, 101, 104, 102]
SEEDS = (19, 20, 21)
TRAIN_AMPLITUDES = (1.1, 0.9)
TEST_AMPLITUDES = (0.7, 1.3)
EPOCHS = 6


def probes(category):
    pairs = torch.zeros(len(TEST_AMPLITUDES), 2, 64)
    pairs[:, 0, category] = torch.tensor(TEST_AMPLITUDES)
    pairs[:, 0, 7] = 0.03  # unseen nuisance channel
    pairs[:, 1, 8] = 1.0  # identical query for every association
    return pairs, [LABELS[category]] * len(pairs)


@torch.no_grad()
def train_fixture(seed, width):
    """Fixed selective afferents, learned decoder. No production snapshots."""
    cortex = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=128,
                                      n_in=64, seed=seed)
    for col in cortex.columns:
        col.pyr.cfg.stochastic = False
        col.pyr.cfg.background_poisson_hz = 0.0
        col.pyr.cfg.c_m = 0.1
        col.dendrite.w_syn.zero_()
        col.dendrite.alpha.zero_()
        col.w_rec.w_slow.zero_()
        col.w_fb.w_slow.zero_()
        col.w_ff.w_slow.zero_()
        col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True)
        col.w_ff.enable_block_sparse = False
    cue, query = cortex.columns
    for category in range(len(LABELS)):
        first = 8 * category
        cue.w_ff.w_slow[first:first + width, category] = 2.0
    cue.w_ff.w_slow[0, 6] = 2.0  # equal-weight control, never driven
    query.w_ff.w_slow[32:36, 8] = 2.0
    loop = CoincidenceLanguageLoop(cortex, seed=seed)
    loop.learning_rate = 0.6
    loop.ensure_tokens(TOKENS)
    initial = cortex.export_state_dict()
    basis = torch.eye(64)
    for epoch in range(EPOCHS):
        for category, target in enumerate(LABELS):
            cortex.load_state_dict(initial)
            x = basis[category] * TRAIN_AMPLITUDES[epoch % len(TRAIN_AMPLITUDES)]
            presentation(loop, x, onset=True)
            presentation(loop, basis[8], onset=False, teacher=target)
    cortex.load_state_dict(initial)
    return loop


def run():
    groups = {}
    runs = []
    for width in (1, 2):
        for seed in SEEDS:
            loop = train_fixture(seed, width)
            for category in range(len(LABELS)):
                pairs, targets = probes(category)
                for name, post, pre in (("cue", 8 * category, category), ("silent", 0, 6)):
                    report = probe_synaptic_importance(loop, pairs, targets,
                                                       zone=0, post=post, pre=pre)
                    groups.setdefault(f"{name}_width_{width}", []).extend(report["cases"])
                    runs.append(dict(seed=seed, width=width, category=category,
                                     intervention=name, report=report))
    return dict(scope="synthetic two-tick Coincidence SLL association", torch=torch.__version__,
                seeds=SEEDS, epochs=EPOCHS, train_amplitudes=TRAIN_AMPLITUDES,
                test_amplitudes=TEST_AMPLITUDES, threads=torch.get_num_threads(),
                groups={key: summarize(rows) for key, rows in groups.items()}, runs=runs,
                diagnosis_only=True, release_permitted=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = run()
    print(json.dumps(result, indent=2, allow_nan=False))
