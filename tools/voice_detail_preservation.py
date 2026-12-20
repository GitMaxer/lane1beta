"""Audit growth on stored real frames. Count first winner changes only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_population_credit import load,require,select


def run(d,n):
    import torch
    control=read(d,"direct",n)
    series=select(load(d,f"direct{n}"),"free")
    tapes=read(d,"free_direct_full",n)
    baseline=[]
    for row,tape in zip(series,tapes,strict=True):
        x=tape["x"]
        require(voice.fingerprint(x)==row["x_hash"],"Different captured input")
        baseline.append((row,x))
    for arm in ("direct","grown","selective","partial_lexical","partial_successor"):
        data=read(d,arm,n)
        ids=data["ids"]
        require(ids[:len(control["ids"])]==control["ids"],"Remapped vocabulary")
        w=data["W"]
        for row,x in baseline:
            scores=x@w
            first=next((i for i,t in enumerate(row["ids"]) if ids[int(scores[i].argmax())]!=t),None)
            if arm=="direct":
                require(first is None,"Baseline prediction mismatch")
            voice.record(stage="retention",arm=arm,seed=n,index=row["index"],group=row["group"],
                         originally_exact=row["exact"],first=first,
                         preferred=None if first is None else ids[int(scores[first].argmax())],
                         reference=None if first is None else row["ids"][first])
    voice.record(stage="seed_complete",seed=n)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        run(Path(sys.argv[1]),n)
    voice.record(stage="checked")
