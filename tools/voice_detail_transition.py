"""What must a local synaptic update learn when a verified word is added?"""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_detail_growth import evaluate
from voice_selective_fit import read
from rescore_population_credit import require


def windows(targets, novel, successor):
    """The causal horizon ends at the response boundary, never the next prompt."""
    for sequence in targets:
        previous=False
        for word in sequence:
            active=word in novel
            yield active or (successor and previous)
            previous=active


def update(base,expanded,events,arm):
    import torch
    from ziwago.cognition.language.local_projector import LocalProjector
    ids=expanded["ids"]
    novel=set(ids)-set(base["ids"])
    loop=SimpleNamespace(w_projector=torch.zeros_like(expanded["W"]),d_features=len(base["W"]),
                         token_ids=ids,last_spike_nonzero=True)
    stats=LocalProjector.resume(loop,base["statistics"])
    receipts={}
    for e in events:
        require(e["uid"] not in receipts and voice.fingerprint(e["x"])==e["hash"],"Teaching drift")
        if not all(e["observed"]):
            receipts[e["uid"]]=[]
            continue
        require(all(e["flags"]),"Partial paired recording")
        selected=[]
        mask=windows(e["targets"],novel,arm=="successor")
        for i,(use,x,t) in enumerate(zip(mask,e["x"],sum(e["targets"],[]),strict=True)):
            if use:
                loop.last_features=x
                require(stats.observe(loop,t),"Missing credit")
                selected.append(i)
        receipts[e["uid"]]=selected
    stats.commit(loop)
    count=sum(map(len,receipts.values()))
    require(count==int(stats.counts.sum()-base["statistics"]["counts"].sum()),"Missing updates")
    voice.record(stage="local_fit",arm=arm,rows=count,partial=receipts,
                 projector=voice.fingerprint(loop.w_projector),support=stats.counts.tolist())
    # This is deliberately not a committed profile. Keep the original receipts
    # and expose the partial training positions separately for the comparison.
    return dict(base,ids=ids,statistics=stats.state_dict(),W=loop.w_projector)


def run(d,n):
    import torch
    import numpy as np
    np.random.seed(n)
    base=read(d,"direct",n)
    expanded=read(d,"grown",n)
    events=read(d,"events_extension",n)
    core=voice.build(base["cfg"])
    for arm in ("lexical","successor"):
        data=update(base,expanded,events,arm)
        with (d/f"partial_{arm}{n}.pt").open("xb") as f:
            torch.save(dict(ids=data["ids"],W=data["W"]),f)
        evaluate(core,data,arm)
    voice.record(stage="checked",seed=n,partial_only=True)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
