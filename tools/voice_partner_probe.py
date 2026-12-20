"""Cross only the last committed SLL trace at a matched four-token prefix."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from voice_selective_data import NAMES,relation
from probe_voice_role_fork import marker
from rescore_population_credit import require


def cases():
    # Held-out edges only. Vary one participant and keep the question and prefix fixed.
    for i,(first,a,b) in enumerate(((8,4,7),(9,5,6),(0,4,9),(6,9,5))):
        for loan in (False,True):
            side=(i+int(loan))%2
            def pair(second):
                x,y=(first,second) if side==0 else (second,first)
                return relation(x,y,("watch","scarf","flag","rope")[i],loan,bool(i//2),"Today")[side]
            yield pair(a),pair(b)


def capture(core,cfg,item):
    import torch
    loop=core.spiking_language_loop
    tokens=core.encode_text(item[1])
    require(len(tokens)==6 and set(tokens)<=set(loop.token_ids),"Unknown word")
    rec=dict(prompt=item[0],prefix=tokens[:4],target=tokens[4],active=[])
    def observer(prompt,i,q,out,ids,scores,target):
        rec["active"].append(bool(ids and loop.last_spike_nonzero))
        if i==3:
            rec["history"]=loop.last_features[64:128].clone()
            if hasattr(loop,"partner_trace"):
                rec["trace"]=loop.partner_trace.clone()
        if i==4:
            rec["ids"]=list(ids)
            rec["scores"]=scores.clone()
            rec["features"]=loop.last_features.clone()
            rec["frames"]=[dict(tick_id=int(f.tick_id),**{k:getattr(f,k).clone() for k in
                           ("mesh_activity","mesh_final_source","spikes_by_zone","zone_afferents")})
                           for f in out.zone_event_frames]
    with core.evaluation_context():
        voice.collect(core,cfg,[item],[tokens[:5]],SimpleNamespace(observe=lambda *a:True),
                      True,observer=observer)
    return rec


def intervene(core,rec,donor,kind):
    import torch
    loop=core.spiking_language_loop
    ids=rec["ids"]
    require(ids==loop.token_ids and rec["prefix"]==donor["prefix"] and
            rec["target"]!=donor["target"],"Not a minimal pair")
    view=SimpleNamespace(language_onset=False,zone_event_frames=tuple(
        SimpleNamespace(**frame) for frame in rec["frames"]))
    y,z=ids.index(rec["target"]),ids.index(donor["target"])
    results={}
    saved=loop.export_dynamic_state_dict()
    try:
        for arm in ("intact","zero","rotate","donor","restore"):
            loop.load_dynamic_state_dict(saved)
            loop.last_features[64:128].copy_(rec["history"])
            if "trace" in rec:
                loop.partner_trace.copy_(rec["trace"])
            dest=loop.partner_trace if kind=="trace" else loop.last_features[64:128]
            if arm=="zero":
                dest.zero_()
            if arm=="rotate":
                dest.copy_(rec[kind].roll(1))
            if arm=="donor":
                dest.copy_(donor[kind])
            s=loop.predict(view,ids)
            x=loop.last_features
            torch.testing.assert_close(x@loop.w_projector,s)
            if arm in ("intact","restore"):
                require(torch.equal(s,rec["scores"]) and torch.equal(x,rec["features"]),"Replay drift")
            if kind=="trace":
                require(torch.equal(x[:384],rec["features"][:384]) and
                        torch.equal(x[512:],rec["features"][512:]),"Adjacent signal changed")
            else:
                require(torch.equal(x[:64],rec["features"][:64]) and
                        torch.equal(x[384:],rec["features"][384:]),"Adjacent signal changed")
            results[arm]=dict(winner=ids[int(s.argmax())],rank=1+int((s>s[y]).sum()),
                              donor_rank=1+int((s>s[z]).sum()),gap=float(s[y]-s[z]),scores=s.tolist())
    finally:
        loop.load_dynamic_state_dict(saved)
    return results


def main(d,n,arm):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    np.random.seed(n)
    torch.set_grad_enabled(False)
    src=d.parent/"voice_selective_memory" if arm=="refresh" else d
    profile=read(src,arm,n)
    cfg=profile["cfg"]
    core=voice.build(cfg)
    voice.restore(core,profile,"native")
    start=marker(core)
    voice.record(stage="spec",arm=arm,seed=n,parent=start,ids=profile["ids"],
                 projector=voice.fingerprint(profile["W"]),names={p:core.encode_text(p) for p in
                    NAMES+("Peter","Jane","Paul","Sarah","James","Emma","Jim","Kate")})
    tape=[]
    for i,pair in enumerate(cases()):
        group=[]
        for item in pair:
            row=capture(core,cfg,item)
            require(marker(core)==start,"Root drift")
            group.append(row)
        tape.append(group)
        for rec,donor in (group,group[::-1]):
            participated=all(rec["active"]) and all(donor["active"])
            kind="trace" if "trace" in rec else "history"
            decisions=intervene(core,rec,donor,kind) if participated else {}
            voice.record(stage="intervention",pair=i,kind=kind,prompt=rec["prompt"],prefix=rec["prefix"],
                         target=rec["target"],donor=donor["target"],active=rec["active"],
                         eligible=participated,comparisons=decisions,
                         raster=voice.fingerprint(*(f["spikes_by_zone"] for f in rec["frames"])),
                         ticks=[f["tick_id"] for f in rec["frames"]])
    require(start==marker(core) and voice.frozen(core)==profile["frozen"] and
            torch.equal(core.spiking_language_loop.w_projector,profile["W"]),"Parent drift")
    with (d/f"frames_{arm}{n}.pt").open("xb") as file:
        torch.save(tape,file)
    voice.record(stage="checked",seed=n,arm=arm,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
