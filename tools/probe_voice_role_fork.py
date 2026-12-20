"""Intervene on the question at a shared pre-prompt state. CPU, no learning."""
import hashlib
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from audit_voice_role_exchange import pairs
from probe_voice_credit import instrument
from probe_voice_delivery import parent_id
from rescore_population_credit import load, select, require


def marker(core):
    import numpy as np
    name, keys, pos, have, gauss = np.random.get_state()
    values = (parent_id(core), random.getstate(), core._ensure_local_python_rng().getstate(),
              name, pos, have, gauss)
    return hashlib.sha256(repr(values).encode() + keys.tobytes()).hexdigest()


def run(core, cfg, row):
    import torch
    taps = []
    with instrument(core, None, taps):
        answer = voice.generate(core, row["prompt"], cfg, 8, continuous=True)
    (diag, features, mass, ff), = taps
    require(diag["coverage"] and answer["ids"][0] == diag["address"]["winner"],
            "First step is not a real event decision")
    gold = core.encode_text(row["expected"]) + [core.eos_token_id]
    require(gold[0] == row["target"], "Invalid reference")
    return dict(**diag, **answer, full=answer["ids"] == gold, target=gold[0],
                expected=row["expected"], x=features.tolist(), mass=mass.tolist(),
                ff=voice.fingerprint(ff))


def main(profile, folder):
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(profile, map_location="cpu", weights_only=True)
    cfg = data["cfg"]
    rows = select(load(folder, f"live{cfg['seed']}_r1"), "onset", arm="base")
    reverse = {a["prompt"]: b for a,b in pairs(rows)}
    require(len(reverse) == len(rows) == 32, "Incomplete pairing")
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    start = marker(core)
    projector = voice.fingerprint(data["W"])
    voice.record(stage="spec", cfg=cfg, parent=start, projector=projector)
    for condition in dict.fromkeys(r["condition"] for r in rows):
        with core.evaluation_context():
            group = select(rows, "onset", condition=condition)
            require([v["index"] for v in group] == list(range(8)), "Stream out of order")
            for row in group:
                before = marker(core)
                with core.evaluation_context():
                    require(marker(core) == before, "Fork entry changed")
                    donor = run(core, cfg, reverse[row["prompt"]])
                require(marker(core) == before, "Fork rollback drift")
                source = run(core, cfg, row)
                require(all(source[k] == row[k] for k in (
                    "ids", "poles", "resonance", "ticks", "spikes", "winners", "raster",
                    "address", "full", "answer", "finish")), "Unbranched trajectory changed")
                voice.record(stage="fork", condition=condition, index=row["index"], parent=before,
                             source=source, donor=donor)
        require(marker(core) == start and voice.frozen(core) == data["frozen"]
                and torch.equal(data["W"], core.spiking_language_loop.w_projector)
                and all(torch.equal(getattr(core.dendritic_plateau_readout, k), data["memory"][k])
                        for k in voice.BANK), "Parent, memory or projector changed")
    voice.record(stage="checked", seed=cfg["seed"], parent=start, projector=projector)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
