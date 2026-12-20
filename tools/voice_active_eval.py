"""Auditable autonomous generation across held-out and old participant pairs."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_curriculum import evaluation,challenge
from rescore_population_credit import require
from probe_voice_role_fork import marker


def rollout(core,cfg,prompt,limit):
    import torch
    loop=core.spiking_language_loop
    real=loop.step
    steps=[]
    def intercept(*args,**kwargs):
        scores,out=real(*args,**kwargs)
        require(bool(out.language_onset)==(not steps),"Onset discontinuity")
        x=loop.last_features
        require(scores.shape==(len(loop.token_ids),),"Reduced vocabulary")
        if loop.last_spike_nonzero:
            torch.testing.assert_close(x@loop.w_projector,scores)
        steps.append(dict(x=x.clone(),scores=scores.tolist(),active=bool(loop.last_spike_nonzero),
                          ticks=list(loop.last_mesh_vector_tick_ids),raster=voice.fingerprint(
                              torch.stack([f.spikes_by_zone for f in out.zone_event_frames]))))
        if hasattr(loop,"partner_trace"):
            from ziwago.cognition.language.partner_trace import activation,counterpart
            trace=loop.partner_trace
            if out.language_onset:
                require(torch.equal(trace,counterpart(x[384:512])),"Failure to bind onset")
            else:
                require(steps[0]["trace"]==voice.fingerprint(trace),"Lost branch memory")
            steps[-1].update(trace=voice.fingerprint(trace),read_gate=(
                float(activation(x,loop.partner_gate)) if loop.last_spike_nonzero
                and not out.language_onset else None))
            if loop.last_spike_nonzero and not out.language_onset:
                # Read-only same-frame control. Never feed these scores into generation.
                unbound=loop.last_mesh_vector_bins.mean(0) @ loop.temporal_encoder
                steps[-1]["unbound_population"]=unbound.tolist()
        return scores,out
    with patch.object(loop,"step",intercept):
        out=voice.generate(core,prompt,cfg,limit,continuous=True)
    require(len(steps)>=len(out["ids"]),"Missing decision")
    for step,tid in zip(steps,out["ids"]):
        scores=step["scores"]
        require(step["active"] and loop.token_ids[scores.index(max(scores))]==tid,"Non-neural choice")
    return out,steps


def main(folder,n,arm,mode="standard"):
    require(mode in ("standard","--extended","--challenge","--vocabulary","--partner","--mixed","--cross","--independent","--names","--longer","--focus"),"Unknown evaluation")
    schedule=[] if mode in ("--challenge","--mixed","--cross","--independent","--names","--longer","--focus") else list(evaluation())
    if mode=="--focus":
        from voice_focus_bench import evaluation as focus_cases
        schedule.extend(focus_cases())
    if mode=="--longer":
        from voice_partner_length import evaluation as length_cases
        schedule.extend(length_cases())
    if mode=="--names":
        from voice_partner_vocab import evaluation as named_cases
        schedule.extend(named_cases())
    if mode=="--independent":
        from voice_selective_data import independent
        schedule.extend(independent())
    if mode=="--cross":
        from voice_selective_data import mixed
        schedule.extend((g,rows) for g,rows in mixed() if g.startswith("forward"))
        schedule.append(("fresh",voice.read(folder/"fresh.json")))
    if mode=="--mixed":
        from voice_selective_data import mixed
        schedule.extend(mixed())
    if mode in ("--extended","--challenge"):
        schedule.extend(challenge())
    if mode in ("--vocabulary","--partner"):
        from voice_vocabulary import test_new
        schedule.extend(test_new())
    if mode=="--partner":
        from voice_partner import blind
        schedule.extend(blind())
    prefix={"standard":"","--challenge":"challenge_","--extended":"plus_",
            "--vocabulary":"vocab_","--partner":"partner_","--mixed":"mixed_","--cross":"surface_",
            "--independent":"independent_","--names":"names_","--longer":"longer_","--focus":"focus_"}[mode]
    target=folder/f"trajectory_{prefix}{arm}{n}.pt"
    require(not target.exists(),"Existing trajectory")
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    data=torch.load(folder/f"{arm}{n}.pt",map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    require(cfg["seed"]==n,"Wrong profile")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    receipt=ActiveExperience.from_state(data["experience"])
    if mode=="--focus":
        from voice_partner_fit import expanded_bank
        from voice_focus_bench import EVENTS
        trained={edge for *_,edge in expanded_bank(folder.parent/"voice_partner_trace",n)}
        for a,b,*_ in EVENTS:
            ids=core.encode_text(a)+core.encode_text(b)
            require(len(ids)==2 and set(ids)<=set(loop.token_ids) and
                    tuple(sorted(ids)) not in trained,"Overlapping or unknown test edge")
    if arm in ("elastic","elastic19"):
        from voice_elastic import fit as elastic_fit
        ref,_=elastic_fit(folder,n,arm=="elastic19")
        require(ref["ids"]==data["ids"] and ref["experience"]==data["experience"] and
                "statistics" not in data,"Incorrect constrained profile")
        loop.w_projector.copy_(ref["W"])
    elif arm=="protected":
        from ziwago.cognition.language.local_projector import preserve_contrasts
        prior=torch.load(folder/f"repair{n}.pt",map_location="cpu",weights_only=True)
        full=torch.load(folder/f"links{n}.pt",map_location="cpu",weights_only=True)
        require(data["ids"]==full["ids"] and full["ids"][:len(prior["ids"])]==prior["ids"]
                and prior["frozen"]==full["frozen"]==data["frozen"]
                and data["experience"]==full["experience"] and "statistics" not in data,
                "Invalid contrast profile")
        fit=LocalProjector.resume(loop,full["statistics"])
        fit.commit(loop)
        require(torch.equal(full["W"],loop.w_projector),"Unmatched expansion")
        loop.w_projector.copy_(preserve_contrasts(prior["W"],loop.w_projector))
    else:
        fit=LocalProjector.resume(loop,data["statistics"])
        fit.commit(loop)
    require(torch.equal(loop.w_projector,data["W"]),"Statistics and W differ")
    initial=marker(core)
    if hasattr(loop,"partner_trace"):
        require(not loop.partner_trace.count_nonzero(),"Nonempty working memory at restore")
    limit=10
    voice.record(stage="spec",arm=arm,seed=n,ids=loop.token_ids,cfg=cfg,mode=mode,
                 parent=initial,max_tokens=limit,beam=1,branch=1,ngrams=False,
                 coverage=receipt.stats(),projector=voice.fingerprint(data["W"]))
    tape=[]
    for group,items in schedule:
        with core.evaluation_context():
            require(marker(core)==initial,"Unmatched state")
            for j,(prompt,answer) in enumerate(items):
                result,steps=rollout(core,cfg,prompt,limit)
                gold=core.encode_text(answer)+[core.eos_token_id]
                require(len(gold)==(8 if mode in ("--longer","--focus") and " sent " in answer else 7)
                        and set(gold)<=set(loop.token_ids),"Invalid evaluation")
                x=torch.stack([s.pop("x") for s in steps])
                tape.append(x)
                voice.record(stage="free",group=group,index=j,expected=answer,gold=gold,
                             exact=result["ids"]==gold,detail=steps,x_hash=voice.fingerprint(x),**result)
        require((not hasattr(loop,"partner_trace") or not loop.partner_trace.count_nonzero())
                and marker(core)==initial and voice.frozen(core)==data["frozen"]
                and torch.equal(loop.w_projector,data["W"])
                and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                        for k in voice.BANK),"Unrecovered state")
    with target.open("xb") as f:
        torch.save(tape,f)
    voice.record(stage="checked",arm=arm,seed=n,parent=initial)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],*sys.argv[4:])
