"""Expand to Peter and Jane. Match all teaching frames and preserve earlier statistics."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_active import collect,learn,save
from voice_partner_vocab import NAMES,lessons as name_lessons
from voice_selective_fit import read
from probe_voice_role_fork import marker
from rescore_population_credit import load,require,select


def main(d,n,longer=False):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.partner_trace import read_population,counterpart
    np.random.seed(n)
    torch.set_grad_enabled(False)
    if longer:
        from voice_partner_length import phase_for,lessons
        job=load(d,f"grow{n}")
        base=read(d,"expanded",n)
        data=read(d,"remember",n)
        require(all(voice.fingerprint(p["W"])==select(job,"commit",arm=key)[0]["projector"]
                    for key,p in (("expanded",base),("remember",data))),"Vocabulary profile drift")
    else:
        lessons=name_lessons
        base=read(d.parent/"voice_selective_memory","refresh",n)
        data=read(d,"trace",n)
        spec,=select(load(d,"fit_trace"),"commit",seed=n)
        require(spec["source"]==voice.fingerprint(base["W"]) and
                spec["projector"]==voice.fingerprint(data["W"]),"Bad branch")
    require(data["experience"]==base["experience"] and base["ids"]==data["ids"],"Vocabulary drift")
    cfg=data["cfg"]
    core=voice.build(cfg)
    if longer:
        new_phase=phase_for(core.encode_text,data["phase_map"])
        data=dict(data,phase_map=new_phase)
        base=dict(base,phase_map=new_phase)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    people=[]
    for person in NAMES:
        token,=core.encode_text(person)
        people.append(token)
    journal=ActiveExperience.from_state(data["experience"]).extended(people)
    additions=[]
    for word in (("sent","over") if longer else NAMES[-2:]):
        token,=core.encode_text(word)
        additions.append(token)
    loop.ensure_tokens(additions)
    ids=list(loop.token_ids)
    old=len(base["ids"])
    require(len(ids)==old+2 and ids==base["ids"]+additions and
            torch.equal(loop.w_projector[:,:old],data["W"]),"Invalid lexical extension")
    start=marker(core)
    voice.record(stage="spec",seed=n,ids=ids,parent=start,source=voice.fingerprint(data["W"]),
                 people=people,added=additions,gate=voice.fingerprint(loop.partner_gate))
    physical=[]
    def record_native(sll,out):
        x=sll.last_features.clone()
        if sll.last_spike_nonzero and not out.language_onset:
            x[384:512]=sll.last_mesh_vector_bins.mean(0) @ sll.temporal_encoder
        physical.append((x,out.language_onset))
    events=collect(core,cfg,"sending" if longer else "newnames",d,n,examples=lessons(),event_hook=record_native)
    native=[]
    cursor=0
    for ep in events:
        rows=[]
        for targets in ep["targets"]:
            for index in range(len(targets)):
                x,onset=physical[cursor]
                require(onset==(index==0),"Event misalignment")
                if onset:
                    trace=counterpart(x[384:512])
                elif ep["flags"][len(rows)]:
                    torch.testing.assert_close(read_population(x,trace,data["partner_gate"]),
                                               ep["x"][len(rows),384:512],rtol=0,atol=0)
                rows.append(x)
                cursor+=1
        raw=torch.stack(rows)
        require(torch.equal(raw[:,:384],ep["x"][:,:384]) and torch.equal(raw[:,512:],ep["x"][:,512:]),
                "Unpaired frames")
        native.append(dict(ep,x=raw,hash=voice.fingerprint(raw)))
    require(cursor==len(physical),"Lost observation")
    with (d/f"events_native{'_send' if longer else ''}{n}.pt").open("xb") as file:
        torch.save(native,file)
    # Both directions of one edge must have been observed in full.
    keep=[j for i in range(0,len(events),2) if all(all(e["flags"]) for e in events[i:i+2])
          for j in (i,i+1)]
    require(keep,"No complete edge")
    voice.record(stage="support",matched=keep,total=len(events))
    support=[]
    for key,p,ep in (("sendbase" if longer else "expanded",base,native),
                     ("sendtrace" if longer else "remember",data,events)):
        matrix=loop.w_projector.clone()
        matrix[:,:old].copy_(p["W"])
        fork=dict(p,experience=journal.state_dict(),ids=ids,W=matrix)
        updated,before,after=learn(fork,[ep[i] for i in keep])
        save(d,key,n,updated,before,after)
        support.append(updated["statistics"]["counts"].tolist())
    require(support[0]==support[1] and start==marker(core) and not loop.partner_trace.count_nonzero()
            and torch.equal(loop.w_projector[:,:old],data["W"]) and voice.frozen(core)==data["frozen"]
            and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Source drift or mismatched exposure")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    require(sys.argv[3:] in ([],["--longer"]),"Unknown study")
    main(Path(sys.argv[1]),int(sys.argv[2]),bool(sys.argv[3:]))
