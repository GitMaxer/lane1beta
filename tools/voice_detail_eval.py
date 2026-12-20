"""Free autoregressive decoding with branch/ledger checks and disjoint event pairs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_detail_data import evaluation
from voice_focus_bench import EVENTS
from voice_selective_fit import read
from rescore_population_credit import require
from probe_voice_role_fork import marker


def run(d,n,arm,control="full"):
    import numpy as np
    import torch
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.experience import ActiveExperience
    np.random.seed(n)
    data=read(d,arm,n)
    cfg=data["cfg"]
    require(cfg["seed"]==n,"Wrong seed")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    if "statistics" in data:
        LocalProjector.resume(loop,data["statistics"]).commit(loop)
    require(torch.equal(loop.w_projector,data["W"]),"Statistics disagree with W")
    receipts=ActiveExperience.from_state(data["experience"])
    for a,b,*_ in EVENTS:
        pair=core.encode_text(a)+core.encode_text(b)
        require(len(pair)==2 and receipts.unobserved([pair])==[pair],"Relation overlap")
    if control=="off":
        loop.detail_gate.zero_()
    elif control!="full":
        raise ValueError(control)
    start=marker(core)
    limit=10
    voice.record(stage="spec",arm=arm,control=control,seed=n,cfg=cfg,ids=loop.token_ids,
                 vocabulary=[core.decode_tokens([t]) for t in loop.token_ids] if hasattr(core,"decode_tokens") else None,
                 max_tokens=limit,beam=1,branch=1,ngrams=False,start=start,W=voice.fingerprint(loop.w_projector))
    tape=[]
    for group,rows in evaluation():
        with core.evaluation_context():
            require(start==marker(core),"Unmatched parent")
            for j,(prompt,answer) in enumerate(rows):
                result,steps=rollout(core,cfg,prompt,limit)
                gold=core.encode_text(answer)+[core.eos_token_id]
                require(len(gold)==9 and set(gold)<=set(loop.token_ids),"Unseen target")
                x=torch.stack([s.pop("x") for s in steps])
                tape.append(dict(x=x,memory=loop.detail_trace.clone()))
                voice.record(stage="free",group=group,index=j,expected=answer,gold=gold,
                             exact=result["ids"]==gold,detail=steps,x_hash=voice.fingerprint(x),
                             memory=voice.fingerprint(loop.detail_trace),
                             reads=x[:,516:].reshape(len(x),3,64).norm(dim=2).tolist(),**result)
        require(start==marker(core) and not loop.detail_trace.any() and not loop.detail_pending.any()
                and not loop.partner_trace.any() and torch.equal(loop.w_projector,data["W"])
                and voice.frozen(core)==data["frozen"],"Branch leakage")
    with (d/f"free_{arm}_{control}{n}.pt").open("xb") as f:
        torch.save(tape,f)
    voice.record(stage="checked",seed=n,arm=arm,control=control,rows=len(tape),start=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
