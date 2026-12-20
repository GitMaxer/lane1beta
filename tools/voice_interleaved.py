"""Frozen mixed-wording test. Labels are joined after generation only."""
from pathlib import Path
import sys


def schedules():
    histories = []
    subjects = [("Alice", "Carol"), ("Bob", "David"), ("Carol", "Alice"), ("David", "Bob")]
    for h, items in enumerate((("key", "pen"), ("ball", "toy"))):
        rows = []
        for phase in range(4):
            for j in range(4):
                i = (j + phase + 2*h) % 4
                a,b = subjects[i]
                noun = items[(i//2) ^ h]
                inverse = (i%2) ^ (i//2) ^ h
                when = ("Today","Yesterday")[(i%2) ^ h]
                statement = (f"{b} received a {noun} from {a}." if inverse
                             else f"{a} gave {b} a {noun}.")
                scene = f"{when} {statement}"
                variant = (i%2) ^ (phase%2) ^ h
                receiver = (i//2) ^ (phase//2) ^ h
                verb = (("gave","received"),("handed over","got"))[variant][receiver]
                rows.append(dict(prompt=f"{scene} Who {verb} the {noun}?", event=scene,
                                 expected=(b if receiver else a)+".",giver=a, receiver=b, object=noun,
                                 form="inverse" if inverse else "direct",
                                 role="receiver" if receiver else "giver",
                                 wording="variant" if variant else "canonical"))
        histories.append(rows)
    return histories


def capture(core, cfg, prompt, delta):
    """Read both onset encodings on the live physical frames, commit only the actual decision."""
    from copy import copy
    from unittest.mock import patch
    import torch
    import mesh_voice as voice
    from rescore_population_credit import require
    from ziwago.cognition.language.role_product import role_product
    from ziwago.cognition.language.speech_trace import grounded_zone_trace
    loop=core.spiking_language_loop
    real=loop.step
    starts=[]
    def intercept(*args,**kwargs):
        scores,out=real(*args,**kwargs)
        if not starts:
            require(out.language_onset,"Wrong onset")
            f=out.zone_event_frames
            x=loop.last_features
            rec=dict(event_present=bool(loop.last_spike_nonzero),scores=scores.tolist(),
                     raster=voice.fingerprint(torch.stack([v.spikes_by_zone for v in f])),
                     vector=voice.fingerprint(x), alternatives={})
            if loop.last_spike_nonzero:
                torch.testing.assert_close(x@loop.w_projector,scores)
                if delta is not None:
                    field=grounded_zone_trace(f,n_zones=core.moe_cortex.n_columns,width=64,bins=loop.temporal_bins)
                    view=copy(loop)
                    for tag,arch in (("joint",loop.ROLE_PRODUCT),("separate",loop.ALIGNED_PRODUCT)):
                        view.architecture_id=arch
                        view.event_correction=delta
                        v=view._event_code(field,True,x[-loop.rate_feature_dim:])
                        v[384:512]=role_product(v[:64],view.role_basis)
                        if arch==loop.architecture_id:
                            require(torch.equal(x,v),"Onset reconstruction drift")
                        rec["alternatives"][tag]=(v@loop.w_projector).tolist()
                    rec["afferent_norm"]=float(x[:64].norm())
            starts.append(rec)
        else:
            require(not out.language_onset,"Repeated onset")
        return scores,out
    with patch.object(loop,"step",intercept):
        result=voice.generate(core,prompt,cfg,8,continuous=True)
    require(len(starts)==1,"No decoder observation")
    return dict(**result,**starts[0])


def main(folder,n,arm):
    sys.path.insert(0,str(Path(__file__).parent.resolve()))
    import mesh_voice as voice
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    from probe_voice_role_fork import marker
    from rescore_population_credit import require
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    from voice_relation_fit import MATCHINGS
    require(arm in ("original","joint","separate",*MATCHINGS) and n in (42,43), "Unknown comparison")
    path=(folder.parent/"voice_dynamic_binding"/f"bound{n}.pt" if arm=="original"
          else folder/f"{arm}{n}.pt")
    p=torch.load(path,map_location="cpu",weights_only=True)
    cfg=p["cfg"]
    require(cfg["seed"]==n,"Seed mismatch")
    delta=None
    if arm!="original":
        q=torch.load(folder/f"separate{n}.pt",map_location="cpu",weights_only=True)
        if arm in MATCHINGS:
            from rescore_population_credit import load, select
            trained,=select(load(folder,f"relations{n}"),"fitted",arm=arm)
            require(voice.fingerprint(p["W"])==trained["projector"]
                    and torch.equal(p["event_correction"],q["event_correction"]),"Wrong adaptation")
        else:
            require(torch.equal(p["W"],q["W"]),"Unmatched W")
        require(all(torch.equal(v,q["role_basis"][k])
                    for k,v in p["role_basis"].items()),"Unmatched profile")
        delta=q["event_correction"]
    core=voice.build(cfg)
    voice.restore(core,p,"native")
    start=marker(core)
    voice.record(stage="spec",arm=arm,seed=n,config=cfg,ids=p["ids"],parent=start,
                 correction=None if delta is None else voice.fingerprint(delta),
                 projector=voice.fingerprint(p["W"]),max_tokens=8,beam=1,branch=1)
    for h,items in enumerate(schedules()):
        with core.evaluation_context():
            require(marker(core)==start,"Initial state drift")
            for j,item in enumerate(items):
                out=capture(core,cfg,item["prompt"],delta)
                expected=core.encode_text(item["expected"])+[core.eos_token_id]
                require(len(expected)==3 and set(expected)<=set(p["ids"]),"Target not represented")
                voice.record(stage="free",condition=h,index=j,expected=item["expected"],
                             target=expected[0],exact=out["ids"]==expected,**out)
        require(marker(core)==start and voice.frozen(core)==p["frozen"] and
                torch.equal(core.spiking_language_loop.w_projector,p["W"]) and
                all(torch.equal(getattr(core.dendritic_plateau_readout,k),p["memory"][k])
                    for k in voice.BANK),"Unexpected state change")
    voice.record(stage="checked",seed=n,arm=arm,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
