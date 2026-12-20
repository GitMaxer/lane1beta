"""Laboratory test of alternating FF polarity on silent continuation windows.

Never changes the token onset, VSA/memory input, energy, membrane dynamics,
Mesh competition or window limits. Only the column-side signal is modulated.
"""
import argparse
from contextlib import contextmanager
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mesh_voice as v


@contextmanager
def polarity(core):
    loop = core.spiking_language_loop
    if not getattr(loop, "requires_language_onset", False):
        raise ValueError("Requires timestamped afferent trace")
    life = type(core.life)
    column = type(core.moe_cortex.columns[0])
    original_present, original_column = life.present, column.step
    attempt = 0
    phase = 1

    def step(obj, *args, **kwargs):
        if phase < 0:
            kwargs["x_ff"] = -kwargs["x_ff"]
        return original_column(obj,*args,**kwargs)

    def present(obj, organism, x, *args, **kwargs):
        nonlocal phase, attempt
        onset = kwargs.get("token_event_at_start",True)
        attempt = 0 if onset else attempt + 1
        phase = -1 if attempt % 2 else 1
        try:
            if phase < 0 and kwargs.get("plastic_override") is not False:
                raise RuntimeError("Opposite phase on a plastic step")
            result = original_present(obj,organism,x,*args,**kwargs)
            if phase < 0:
                for frame in result.zone_event_frames:
                    # Return afferent evidence to its original coordinate frame.
                    # The column itself retains its true modulated input.
                    frame.zone_afferents.neg_()
                v.record(stage="phase",negative=True, attempt=attempt,
                         ticks=[f.tick_id for f in result.zone_event_frames],
                         spikes=sum(int(f.spikes_by_zone.count_nonzero()) for f in result.zone_event_frames),
                         winners=sum(int((f.mesh_final_source>=0).sum()) for f in result.zone_event_frames))
            return result
        finally:
            phase = 1

    with patch.object(life,"present",present), patch.object(column,"step",step):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("suite",type=Path)
    args = parser.parse_args()
    args.max_tokens,args.continuous,args.rest_ticks = 32,True,0
    v.verify_limiter()
    sys.path.insert(0,str(v.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(args.model,map_location="cpu",weights_only=True)
    core = v.build(data["cfg"])
    v.restore(core,data,"native")
    with core.evaluation_context(), polarity(core):
        v.evaluate(core,v.read(args.suite),data["cfg"],args)


if __name__ == "__main__":
    main()
