"""Capture teacher events once. No test questions or model responses are taught."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active import EventTape
from voice_detail_data import calibration, lessons, OBJECTS, TIMES
from voice_selective_fit import read
from rescore_population_credit import require
from probe_voice_role_fork import marker


def basis_for(core, phase, *, independent=False):
    import torch
    from ziwago.cognition.language.role_alignment import transport_event, align_span_vectors
    from ziwago.cognition.language.detail_trace import calibrate
    from ziwago.cognition.language.query_preparation import phase_innovations
    mats=[]
    for plain,extended in calibration():
        if independent:
            # Vary the scene while keeping the question constant. Echoes
            # cannot acquire a second copy of the object in this calibration.
            question = plain.split(". ",1)[0]+". Who sent the thing?"
            extended = question+extended[len(plain):]
            plain = question
        inputs=[]
        for prompt in (plain,extended):
            maps = phase["span_maps"]
            ids=transport_event(core.encode_text(prompt),maps,alignment=phase.get("alignment"))
            v=align_span_vectors(ids,torch.stack([core.get_vec64(t) for t in ids]),maps,phase["span_widths"])
            inputs.append(v)
        short,long=inputs
        require(len(short)==len(phase["rms"]) and torch.equal(short,long[:len(short)]),
                "Calibration suffix moved the base sequence")
        require(phase_innovations(long.numpy(),phase)[1]==0,"Misaligned request")
        mats.append(long)
    crossed=torch.stack(mats).reshape(len(TIMES),len(OBJECTS),-1,64)
    # Preserve the physical capture order. The readout aligns the two
    # sensory axes to teacher fields by evidence during consolidation.
    return calibrate(crossed,phase)


def protect_history(core,base,d,n):
    """Measure overlap with old requests before allowing zero-extension of old statistics."""
    import torch
    from voice_phase_novelty import study
    from ziwago.cognition.language.query_preparation import prepare_ordered_residual_input
    from ziwago.cognition.language.detail_trace import validate_basis
    old=study(d,n)
    receipts={key for key,_,ok,flags in base["experience"]["receipts"] if ok and all(flags)}
    require(len(receipts)==len(old) and receipts=={event["uid"] for event in old},"Missing prior observations")
    def stage(p):
        _,info=prepare_ordered_residual_input(core,p,torch.zeros(64),phase=core.voice_phase_map)
        return info["detail_input"]
    prompts=[p for e in old for p,_ in e["views"]]
    projections=torch.stack([stage(p)[0].norm() for p in prompts])
    # Round up one representable step to avoid residual roundoff after normalization.
    peak=projections.max()
    floor=torch.nextafter(peak,torch.ones_like(peak))
    basis=dict(core.voice_detail_basis,floor=floor)
    validate_basis(basis,len(core.voice_phase_map["rms"]))
    core.voice_detail_basis=basis
    require(all(not stage(p).any() for p in prompts),"Old language support changed")
    voice.record(stage="retention",seed=n,prior=len(prompts),triggered=int((projections>0).sum()),
                 peak=float(peak),floor=float(floor),remaining=sum(bool(stage(p).any()) for p in prompts))
    return basis


def capture(d,n,*,direct=False):
    import torch
    import numpy as np
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    np.random.seed(n)
    base=read(d.parent/"voice_event_focus","consolidated",n)
    require(base["architecture_id"]==SLL.PARTNER_TRACE and base["cfg"]["seed"]==n,"Wrong base")
    cfg=dict(base["cfg"],onset_code="detail-trace")
    core=voice.build(cfg)
    loop=core.spiking_language_loop
    basis=basis_for(core,base["phase_map"],independent=direct)
    pairs=list(lessons())
    targets=[core.encode_text(answer)+[core.eos_token_id] for prompt,answer in pairs]
    ids=list(dict.fromkeys([*base["ids"],*(t for row in targets for t in row)]))
    added=ids[len(base["ids"]):]
    voice.record(stage="spec",seed=n,cfg=cfg,base=voice.fingerprint(base["W"]),
                 sites=basis["sites"].tolist(),ids=ids,added=added,lengths=list(map(len,targets)),
                 example=targets[0],source_width=len(base["W"]))
    require(all(len(row)==9 for row in targets) and len(added)==7,"Unexpected BPE layout")
    w=torch.zeros(loop.d_features,len(ids))
    w[:len(base["W"]),:len(base["ids"])]=base["W"]
    migrated=dict(base,architecture_id=loop.architecture_id,detail_basis=basis,
                  detail_gate=loop.detail_gate.clone(),cfg=cfg,ids=ids,W=w)
    voice.restore(core,migrated,"native")
    if direct:
        loop.detail_pooling="sum"
        basis=protect_history(core,base,d,n)
    start=marker(core)
    episodes=[]
    for offset in range(0,len(pairs),8):
        with core.evaluation_context():
            for pair,gold in zip(pairs[offset:offset+8],targets[offset:offset+8],strict=True):
                tape=EventTape()
                memory=[]
                def observe(prompt,i,q,out,vocab,scores,tid):
                    tape.begin(loop,tid)
                    require(gold[i]==tid and prompt==pair[0] and len(memory)==i,"Unmatched label")
                    if loop.last_spike_nonzero:
                        require(list(vocab)==ids,"Vocabulary changed")
                        torch.testing.assert_close(loop.last_features@w,scores)
                    memory.append(loop.detail_trace.clone())
                voice.collect(core,cfg,[pair],[gold],tape,True,observer=observe)
                x=torch.stack(tape.features)
                require(len(memory)==len(gold) and all(torch.equal(m,memory[0]) for m in memory)
                        and not x[:,516:].any(),"Leaking detail trace")
                episodes.append(dict(pair=pair,gold=gold,x=x,observed=tape.flags,memory=memory[0]))
                voice.record(stage="memory",prompt=pair[0],norms=memory[0].norm(dim=1).tolist(),
                             observed=tape.flags,ids=gold,trace=voice.fingerprint(memory[0]))
        require(start==marker(core) and not loop.detail_trace.any() and not loop.detail_pending.any()
                and torch.equal(w,loop.w_projector) and voice.frozen(core)==base["frozen"],"Teacher state drift")
    result=dict(basis=basis,episodes=episodes,ids=ids,cfg=cfg,architecture_id=loop.architecture_id,
                source=voice.fingerprint(base["W"]))
    prefix="physical" if direct else "study"
    with (d/f"{prefix}{n}.pt").open("xb") as f:
        torch.save(result,f)
    voice.record(stage="teacher",n=n,questions=len(episodes),active=sum(sum(e["observed"]) for e in episodes),
                 committed=sum(bool(e["memory"].any()) for e in episodes),start=start)
    return result,base


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    capture(Path(sys.argv[1]),int(sys.argv[2]))
