"""Free role questions on a trained contact profile, including physiological forks."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_role_fork import marker
from rescore_population_credit import load, require, select


def generate(core, cfg, row):
    import torch
    from ziwago.cognition.language.cell_binding import bind_contacts
    loop=core.spiking_language_loop
    real=loop.step
    seen=[]
    def step(*args,**kw):
        scores,out=real(*args,**kw)
        if not seen:
            require(out.language_onset and loop.last_spike_nonzero,"Missing fresh event")
            x=loop.last_features
            frames=out.zone_event_frames
            carrier=loop.architecture_id==loop.CELL_CARRIER
            bound=bind_contacts(frames,control="zone" if carrier else "cell")
            torch.testing.assert_close(x[384:512],bound,rtol=0,atol=0)
            torch.testing.assert_close(x@loop.w_projector,scores)
            if carrier:
                # Null: keep the spiking and positive-drive gates, remove
                # individual response magnitude within every eligible row.
                from dataclasses import replace
                normalized=[replace(f,cell_contacts={
                    z:(i,torch.nn.functional.normalize(v,dim=1))
                    for z,(i,v) in f.cell_contacts.items()}) for f in frames]
                rotated=bind_contacts(normalized,control="zone")
            else:
                rotated=bind_contacts(frames,control="rotate")
            no_cell=x.clone()
            no_cell[384:512]=0
            alternate=x.clone()
            alternate[384:512]=rotated
            seen.append(dict(x=x.tolist(),scores=scores.tolist(),
                             without=(no_cell@loop.w_projector).tolist(),
                             rotated=(alternate@loop.w_projector).tolist(),
                             supported=bool(bound.any()),ticks_onset=len(frames),
                             raster=voice.fingerprint(torch.stack([f.spikes_by_zone for f in frames]))))
        return scores,out
    with patch.object(loop,"step",step):
        r=voice.generate(core,row["prompt"],cfg,8,continuous=True)
    (first,)=seen
    require(r["ids"][0]==loop.token_ids[first["scores"].index(max(first["scores"]))],
            "Unexplained free decision")
    expected=core.encode_text(row["expected"])+[core.eos_token_id]
    return dict(**r,**first,expected=row["expected"],target=expected[0],full=r["ids"]==expected)


def main(profile, folder):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_grad_enabled(False)
    data=torch.load(profile,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    n=cfg["seed"]
    np.random.seed(n)
    branches=select(load(folder.parent/"voice_population_credit",f"fork{n}"),"fork")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    loop=core.spiking_language_loop
    require(loop.architecture_id in (loop.CELL_CONTACTS,loop.CELL_CARRIER)
            and len(branches)==32,"Incompatible study")
    voice.record(stage="spec",profile=n,config=cfg,parent=start,ids=data["ids"],
                 projector=voice.fingerprint(data["W"]))
    for block in dict.fromkeys(r["condition"] for r in branches):
        with core.evaluation_context():
            for r in select(branches,"fork",condition=block):
                before=marker(core)
                with core.evaluation_context():
                    require(marker(core)==before,"Fork start drift")
                    donor=generate(core,cfg,r["donor"])
                require(marker(core)==before,"Fork rollback drift")
                source=generate(core,cfg,r["source"])
                # At the first turn the old and new profiles share the same history.
                for side,actual in (("donor",donor),("source",source)):
                    if r["index"]==0:
                        old=r[side]
                        require(actual["raster"]==old["raster"] and actual["x"][:384]==old["x"][:384]
                                and actual["x"][512:]==old["x"][512:], "Intervention escaped its block")
                voice.record(stage="episode",condition=block,index=r["index"],parent=before,
                             donor=donor,source=source)
        require(marker(core)==start and voice.frozen(core)==data["frozen"]
                and torch.equal(loop.w_projector,data["W"])
                and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                        for k in voice.BANK),"Changed parent, projector or bank")
    voice.record(stage="checked",seed=n,parent=start,projector=voice.fingerprint(loop.w_projector))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
