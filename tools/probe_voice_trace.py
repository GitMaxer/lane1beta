"""State-transfer audit, on calibration pairs only. No output-weight updates."""
import argparse
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_voice as voice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("voice_train.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new diagnostic directory")
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.speech_trace import grounded_zone_trace
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = data["cfg"]
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    c = core.moe_cortex
    c.capture_zone_afferents = True
    loop = core.spiking_language_loop
    pairs = voice.read(args.data)
    lookup = {p:i for i,(p,_) in enumerate(pairs)}
    if len(lookup) != len(pairs) or len(pairs) < 3:
        raise ValueError("Need distinct prompts and multiple histories")
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "frozen.npz", W=loop.w_projector.numpy(),
                        E=loop.mesh_vector_encoder.numpy(), T=loop.temporal_encoder.numpy(),
                        ids=np.asarray(loop.token_ids))
    (args.output / "protocol.json").write_text(json.dumps(
        dict(cfg=cfg, frozen=data["frozen"], model=voice.fingerprint(data["W"]),
             train=pairs), ensure_ascii=False, indent=2), encoding="utf-8")

    class Frozen:
        def observe(self, loop, target):
            return bool(loop.last_spike_nonzero)

    def observe(prompt, pos, q, out, ids, scores, target):
        frames = out.zone_event_frames
        field = grounded_zone_trace(frames, n_zones=c.n_columns, width=c.n_in,
                                    bins=loop.temporal_bins)
        ticks = [f.tick_id for f in frames]
        if tuple(ticks) != loop.last_mesh_vector_tick_ids:
            raise RuntimeError("Physical clock mismatch")
        if (not loop.last_spike_nonzero) and field.count_nonzero():
            raise RuntimeError("Grounded evidence on a silent presentation")
        source = torch.cat([f.mesh_final_source for f in frames], dim=0)
        activity = torch.cat([f.mesh_activity for f in frames], dim=0)
        ff = torch.stack([f.zone_afferents[:, 0] for f in frames])
        rates = torch.stack([f.spikes_by_zone[:, 0] for f in frames])
        idx = loop.token_to_col[target]
        np.savez_compressed(args.output / f"{condition}_{lookup[prompt]:03d}_{pos:03d}.npz",
            pair=lookup[prompt], position=pos, target=idx, tick=np.asarray(ticks),
            features=loop.last_features.numpy(), scores=scores.numpy(), query=q.numpy(),
            input=out.presented_input.numpy(), field=field.numpy(), source=source.numpy(),
            activity=activity.numpy(), ff=ff.numpy(), raster=rates.numpy(),
            observed=loop.last_spike_nonzero, first_pole=core.last_selected_ca3_pole_indices[:1])

    # Same prompted facts and teacher prefixes, different preceding utterances.
    for condition, order in (("independent", pairs), ("forward", pairs), ("reverse", pairs[::-1])):
        targets = [core.encode_text(a) + [core.eos_token_id] for _, a in order]
        if condition == "independent":
            voice.collect(core, cfg, order, targets, Frozen(), False, observer=observe)
        else:
            with core.evaluation_context():
                voice.collect(core, cfg, order, targets, Frozen(), True, observer=observe)
        if voice.frozen(core) != data["frozen"] or not torch.equal(loop.w_projector, data["W"]):
            raise RuntimeError("Measurement changed frozen weights")
        voice.record(stage="condition", name=condition, rows=sum(map(len,targets)))


if __name__ == "__main__":
    main()
