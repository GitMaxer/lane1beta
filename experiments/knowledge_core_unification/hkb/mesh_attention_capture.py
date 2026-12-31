"""Paired HKB-08 CPU observations and isolated chemistry interventions on their owner."""

from dataclasses import asdict

import numpy as np

from ..hmce.vsa2_projector.resonant_binding import metabolism_from_arrays
from .contract import require
from .mesh_capture import digest, digest_string, read, run_capture

PRIMARY = (12301, 12323, 12347)
REPEAT = (12401, 12409)


def chemistry(core, owner, torch):
    from ziwago.organism.trainer_handoff import data_sha256

    chem = core.chemistry
    a, d = chem.zone_atp, chem.zone_ado
    a0, d0 = a.clone(), d.clone()

    def pin():
        return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))

    def encoder():
        v = core.vsa_encoder
        return [
            digest(t.detach().cpu().double().numpy())
            for t in (v.hashed_sdr.micro_weights, v.w_proj, v.base_active_bins)
        ]

    def clock():
        return int(chem.tick), int(core.moe_cortex.global_clock_tick)

    before, start = encoder(), clock()
    require(pin() == owner, "different post-capture owner")
    arms = {}
    with torch.no_grad():
        try:
            for label, scale, extra in (
                ("normal", 1.0, 0.0),
                ("atp", 0.5, 0.0),
                ("ado", 1.0, 0.5),
                ("empty", 0.1, 0.0),
            ):
                a.copy_(a0).mul_(scale)
                d.copy_(d0).add_(extra)
                arrays = [v.detach().cpu().double().numpy() for v in (a, d, a0, d0)]
                state = metabolism_from_arrays(*arrays)
                require(clock() == start and encoder() == before, "intervention drift")
                arms[label] = {
                    "state": asdict(state),
                    "ceiling": state.ceiling(),
                    "means": [float(v.mean()) for v in arrays[:2]],
                    "signals": [digest(v) for v in arrays[:2]],
                }
        finally:
            a.copy_(a0)
            d.copy_(d0)
    require(
        clock() == start
        and encoder() == before
        and pin() == owner
        and torch.equal(a, a0)
        and torch.equal(d, d0),
        "failed chemistry rollback",
    )
    return {"arms": arms, "encoder": before, "clock": start, "restored": owner}


def load(path):
    data, meta = read(path, seeds=PRIMARY, replication=REPEAT)
    verify_probe(meta)
    return data, meta


def verify_probe(meta):
    p = meta["probe"]
    require(
        p["restored"] == meta["owner"] and p["clock"] == meta["start"]
        and len(p["encoder"]) == 3 and all(digest_string(x) for x in p["encoder"]),
        "probe rollback"
    )
    rows = p["arms"]
    require(type(rows) is dict and set(rows) == {"normal", "atp", "ado", "empty"}, "probe arms")
    baseline = rows["normal"]["means"]
    for key, ceiling in (("normal", 512), ("atp", 256), ("ado", 256), ("empty", 0)):
        arm = rows[key]
        require(type(arm["ceiling"]) is int and len(arm["means"]) == 2
                and all(type(v) in (float,int) and np.isfinite(v) for v in arm["means"])
                and len(arm["signals"]) == 2 and all(digest_string(x) for x in arm["signals"])
                and type(arm["state"]) is dict and set(arm["state"]) == {"atp_reserve","ado_burden"}
                and all(type(v) in (float,int) and np.isfinite(v) and 0 <= v <= 1
                        for v in arm["state"].values()), "typed probe receipt")
        state = metabolism_from_arrays(
            *[np.array([v]) for v in arm["means"] + baseline]
        )
        require(
            asdict(state) == arm["state"]
            and state.ceiling() == arm["ceiling"] == ceiling,
            "chemistry probe mismatch",
        )


if __name__ == "__main__":
    run_capture(PRIMARY, REPEAT, chemistry)
