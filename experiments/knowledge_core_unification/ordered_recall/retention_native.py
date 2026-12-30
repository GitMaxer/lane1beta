"""Sequential test with disjoint actors and shared response vocabulary. No old-actor rehearsal."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

import design
import native
import retention_panel as panel
from prompts import unit
from tools.probes.frontier_geometry_native import ExternalEvaluationBackupCache, require, vector
from tools.probes.native_full_vocab_retention import check_vocab, digest, source_identity, verify_source_identity


def run(root, seed):
    for name, known in native.LOCAL_ASSET_SHA.items():
        require(hashlib.sha256((root/"data"/"gpt2"/name).read_bytes()).hexdigest() == known, "assets")
    identity = source_identity()
    require(bool(identity["source_checkout_sha"]) and identity["source_checkout_tracked_dirty"] is False,
            "dirty source")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    native.emit("start", seed=seed, mode="sequential", actor=panel.FIRST[seed], source=identity,
                shape=[4, 256], vocab=50257)
    core = native.Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                       speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        labels = {w: native.observer.case(core, w, "Repeat "+w+"?", w).target for w in design.VALUES}
        require(len(set(labels.values())) == 4 and core.eos_token_id == 50256, "unique singletons")
        core.encode_text(native.observer.WORDS[0])
        dictionary = {}
        for word in (*design.PEOPLE, "pause"):
            dictionary[word] = unit(np.mean([vector(core.get_vec64(t)) for t in core.encode_text(word)], axis=0))
        encode = dictionary.__getitem__
        with core.evaluation_context():
            for t in panel.queries():
                prompt_ids = core.encode_text(t.prompt)
                require(not set(prompt_ids).intersection(labels.values())
                        and core.decode_tokens(prompt_ids).strip() == t.prompt, "literal questions")
        native.emit("init", owner=digest(core), labels=labels, axes={w: native.sha(x) for w,x in dictionary.items()})
        # Both sets of documentary sources are available throughout. The second actor
        # has no corresponding native training before the midpoint.
        bank = native.observations()
        for wave in range(1, 2*panel.PER_ACTOR+1):
            native.teach(core, panel.schedule(seed, wave), labels, bank, encode, wave, "focus")
            if wave % panel.PER_ACTOR:
                continue
            block = "mid" if wave == panel.PER_ACTOR else "end"
            owner = digest(core)
            with ExternalEvaluationBackupCache() as cache:
                for i, trial in enumerate(panel.queries()):
                    def read():
                        return native.measure(core, ids, cache, labels, trial, bank, encode, "aligned", "release")
                    row = read()
                    native.emit("speech", block=block, **row)
                    if i == 0:
                        require(row == read(), "unstable repeat")
            require(digest(core) == owner, "owner drift")
            native.emit("block", block=block, owner=owner, count=i+1, restored=True, repeat="A0.2")
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        native.emit("end", owner=owner, total=34, installed=False, restored=True)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=tuple(panel.FIRST))
    args = cli.parse_args()
    run(args.assets, args.seed)
