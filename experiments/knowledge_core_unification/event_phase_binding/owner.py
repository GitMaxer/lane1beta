"""Single-thread, disposable Flat only. No private assets or checkpoint."""
from __future__ import annotations

import hashlib
import random
from contextlib import contextmanager

import numpy as np
import torch

import cohort
import design
import native
from native import EOS, observer, require, vector
from prompts import unit


@contextmanager
def fresh(root, seed):
    for name, known in native.LOCAL_ASSET_SHA.items():
        require(hashlib.sha256((root/"data"/"gpt2"/name).read_bytes()).hexdigest() == known,
                "GPT-2 asset mismatch")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    core = native.Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                       speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        loop = core.spiking_language_loop
        require(getattr(loop, "decoder_axis", None) is None and loop.d_features == 516,
                "requires uncalibrated coincidence")
        loop.ensure_tokens(ids)
        native.check_vocab(core, ids)
        labels = {w: observer.case(core, w, "Repeat "+w+"?", w).target for w in cohort.vocabulary(seed)}
        require(len(set(labels.values())) == 4 and core.eos_token_id == EOS, "unique singletons")
        core.encode_text(observer.WORDS[0])
        axes = {w: unit(np.mean([vector(core.get_vec64(t)) for t in core.encode_text(w)], axis=0))
                for w in (*design.PEOPLE, "pause")}
        panel = [t for w in range(1, 13) for t in cohort.lessons(seed, w, 0)]
        panel += cohort.held(seed, False, 0) + cohort.negatives()
        for t in panel:
            pieces = core.encode_text(t.prompt)
            require(not set(pieces).intersection(labels.values())
                    and core.decode_tokens(pieces).strip() == t.prompt, "literal question")
        yield core, ids, labels, axes
    finally:
        core.close()
