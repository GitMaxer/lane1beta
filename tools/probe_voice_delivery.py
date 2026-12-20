"""Compare bounded cortical recovery from a shared physiological and RNG state."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice


def parent_id(core):
    import torch
    loop = core.spiking_language_loop
    h = hashlib.sha256()
    h.update(str((int(core.chemistry.tick), core.moe_cortex.global_clock_tick)).encode())
    h.update(voice.fingerprint(
        torch.get_rng_state(), loop.last_features,
        *(x for col in core.moe_cortex.columns for x in
          (col.pyr.v_s, col.pyr.v_d, col.pyr.v_a, col.pyr.theta, col.pyr.refr, col.pyr.ca,
           col.pyr.down_phase_mask, col.pyr.energy, col.w_ff.u_syn, col.w_ff.eligibility))
    ).encode())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--arms", nargs="+", default=["observe", "available", "compete"])
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    from ziwago.cortex.afferent_delivery import delivery_experiment, MODES
    if len(set(args.arms)) != len(args.arms) or not set(args.arms) <= set(MODES):
        parser.error("Choose distinct recovery arms")
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = data["cfg"]
    if not cfg.get("first_event") or not cfg["recovery"] or cfg["columns"] != 2:
        parser.error("Expected two columns and event-terminated bounded recovery")
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    projector = core.spiking_language_loop.w_projector
    initial = voice.fingerprint(projector)
    prompts = [item["prompt"] for item in voice.read(args.cases)]
    with core.evaluation_context():
        if args.prefix:
            for item in voice.read(args.prefix):
                voice.record(stage="prefix", **voice.generate(core, item["prompt"], cfg, 32, continuous=True))
        parent = parent_id(core)
        voice.record(stage="fork", tick=int(core.chemistry.tick), parent=parent, arms=args.arms)
        for arm in args.arms:
            with core.evaluation_context(), delivery_experiment(core, arm) as trace:
                if parent_id(core) != parent:
                    raise RuntimeError("Branch starts differ")
                for prompt in prompts:
                    trace.clear()
                    result = voice.generate(core, prompt, cfg, 32, continuous=True)
                    voice.record(stage="free", arm=arm, parent=parent, delivery=trace, **result)
                if (voice.frozen(core) != data["frozen"]
                        or voice.fingerprint(core.spiking_language_loop.w_projector) != initial):
                    raise RuntimeError("Unexpected parameter change")
            if parent_id(core) != parent:
                raise RuntimeError("Failure to restore shared branch state")
        voice.record(stage="checked", parent=parent, projector=voice.fingerprint(
            core.spiking_language_loop.w_projector), frozen=voice.frozen(core))


if __name__ == "__main__":
    main()
