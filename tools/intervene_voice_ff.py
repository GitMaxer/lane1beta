"""Intervene on real feed-forward transmission inside each layer at inference.

No new excitatory current. The permutation moves the complete transmitted
signal within each anatomical layer. Afferents, dendritic tree, tonic drive,
noise and membrane parameters are left in place.
"""
from contextlib import ExitStack, contextmanager
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_roles import first
from probe_voice_delivery import parent_id
from probe_voice_population import rotate_layers, observe, firing_summary


@contextmanager
def move_drive(cols):
    import torch
    from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD
    measurements = [[] for _ in cols]
    with ExitStack() as stack:
        for i,col in enumerate(cols):
            fn = col.w_ff.drive
            def driven(x,*args,_i=i,_fn=fn,**kwargs):
                original,gate = _fn(x,*args,**kwargs)
                column = cols[_i]
                moved = rotate_layers(original,column.layer_slices)
                for sl in column.layer_slices.values():
                    if not torch.equal(original[...,sl].sort().values, moved[...,sl].sort().values):
                        raise RuntimeError("Layer contents changed")
                syn = column.w_ff
                w = syn._effective_weight().clone()
                actual = torch.where(x.abs()>SPARSE_INPUT_THRESHOLD,x,torch.zeros_like(x))
                estimate = actual @ w.T
                if gate is not None:
                    estimate = estimate * gate[1]
                torch.testing.assert_close(original,estimate,atol=1.e-7,rtol=1.e-5)
                measurements[_i].append((actual.clone(),original.clone(),w,
                                          int(gate[1].sum()) if gate is not None else -1))
                return moved,gate
            stack.enter_context(patch.object(col.w_ff,"drive",driven))
        yield measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    opt = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD
    torch.set_grad_enabled(False)
    data = torch.load(opt.model,map_location="cpu",weights_only=True)
    cfg = data["cfg"]
    rows = voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    core = voice.build(cfg)
    voice.restore(core,data,"native")
    cols=core.moe_cortex.columns
    parent=parent_id(core)
    opt.out.mkdir(exist_ok=False)
    initial = torch.stack([c.w_ff._effective_weight().clone() for c in cols])
    gains = torch.stack([c.ff_layer_gain.flatten() for c in cols])
    permutation = torch.stack([rotate_layers(torch.arange(cfg["width"]),c.layer_slices)
                               for c in cols])
    with (opt.out/"layout.npz").open("xb") as f:
        np.savez_compressed(f,w=initial.numpy(),gains=gains.numpy(),
                            origin=permutation.numpy(),threshold=SPARSE_INPUT_THRESHOLD)
    voice.record(stage="spec",cfg=cfg,parent=parent,ff=voice.fingerprint(initial),
                 threshold=SPARSE_INPUT_THRESHOLD)
    for j,row in enumerate(rows):
        if row["split"]!="heldout":
            continue
        with core.evaluation_context(),observe(core,"base") as (log,_),move_drive(cols) as measured:
            report,state = first(core,row,cfg)
        if parent!=parent_id(core):
            raise RuntimeError("Branch drift")
        n=len(report["ticks"])
        old=np.load(opt.model.parent/(opt.model.stem+"_frames")/f"{j:03d}.npz")
        previous=torch.from_numpy(old["fired"])
        expected=torch.stack([rotate_layers(x,c.layer_slices) for x,c in zip(previous,cols,strict=True)])
        if not torch.equal(state["query"],torch.from_numpy(old["query"])):
            raise ValueError("Different query")
        if not torch.equal(state["ff_first"],torch.from_numpy(old["ff_first"])):
            raise ValueError("Different first afferents")
        for i,h in enumerate(log):
            if not torch.equal(torch.stack([r["spikes"] for r in h[-n:]]),
                               state["raster"][:,i].reshape(n,-1).bool()):
                raise ValueError("Unexpected event packet")
        deltas = [max(float((w-initial[i]).abs().max()) for x,y,w,g in h)
                  for i,h in enumerate(measured)]
        opened = [sorted({g for x,y,w,g in h}) for h in measured]
        with (opt.out/f"{j:03d}.npz").open("xb") as f:
            np.savez_compressed(f,**{key:torch.stack([torch.stack([row[k] for row in h])
                  for h in measured]).numpy() for k,key in enumerate(["x","drive"])})
        voice.record(stage="redirect",index=j,old=previous.nonzero().tolist(),
                     predicted=expected.nonzero().tolist(),actual=state["fired"].nonzero().tolist(),
                     routed_exact=torch.equal(state["fired"],expected),
                     old_ticks=len(old["tick"]),first=report,gate_open=opened,max_delta=deltas,
                     cells=[firing_summary(h) for h in log])
        old.close()
    if voice.frozen(core)!=data["frozen"] or not torch.equal(core.spiking_language_loop.w_projector,data["W"]):
        raise RuntimeError("Frozen weights changed")
    voice.record(stage="checked",parent=parent,frozen=data["frozen"],
                 projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
