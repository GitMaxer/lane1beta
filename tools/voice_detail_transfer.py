"""Anaphoric object probe and full decoder ablation in matched sessions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_detail_data import evaluation
from voice_selective_fit import read
from rescore_population_credit import require
from probe_voice_role_fork import marker


def probes():
    cases,_=evaluation()
    for i,(prompt,answer) in enumerate(cases[1]):
        if (i//2)%2 != (i//4)%2:
            continue
        scene,question=prompt.split(". ",1)
        stem=question.split(" the ",1)[0]
        yield scene+". "+stem+" the item? Give details.",answer


def run(d,n,arm):
    import torch
    import numpy as np
    from ziwago.cognition.language.query_preparation import prepare_ordered_residual_input
    from voice_phase_novelty import study
    np.random.seed(n)
    data=read(d,arm,n)
    core=voice.build(data["cfg"])
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    old=[p for e in study(d,n) for p,_ in e["views"]]
    require(len(old)==190,"Missing old lesson")
    def residual(p):
        _,info=prepare_ordered_residual_input(core,p,torch.zeros(64),phase=core.voice_phase_map)
        return float(info["detail_input"].norm())
    legacy={p:v for p in old if (v:=residual(p))>0}
    voice.record(stage="spec",arm=arm,seed=n,ids=loop.token_ids,cfg=data["cfg"],max_tokens=10,
                 beam=1,branch=1,ngrams=False,original_inputs=len(old),unexpected=legacy,
                 projector=voice.fingerprint(loop.w_projector))
    start=marker(core)
    gate=loop.detail_gate.clone()
    modes=("full","off","new_phrase") if arm=="direct" else ("full","off")
    for mode in modes:
        loop.detail_gate.copy_(torch.zeros_like(gate) if mode=="off" else gate)
        with core.evaluation_context():
            require(start==marker(core),"Different initial state")
            for j,(prompt,answer) in enumerate(probes()):
                if mode=="new_phrase":
                    prompt=prompt.replace("the item?", "the package?")
                result,steps=rollout(core,data["cfg"],prompt,10)
                gold=core.encode_text(answer)+[core.eos_token_id]
                for s in steps:
                    x=s.pop("x")
                    s["norms"]=x[516:].view(3,64).norm(dim=1).tolist()
                    if mode=="off":
                        require(not x[516:].any(),"Ablation failed")
                voice.record(stage="transfer",group=mode,index=j,expected=answer,gold=gold,
                             exact=result["ids"]==gold,detail=steps,**result)
        require(start==marker(core) and not loop.detail_trace.any() and not loop.detail_pending.any()
                and torch.equal(loop.w_projector,data["W"]) and voice.frozen(core)==data["frozen"],
                "State drift")
    loop.detail_gate.copy_(gate)
    voice.record(stage="checked",seed=n,arm=arm)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
