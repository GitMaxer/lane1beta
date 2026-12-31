"""Fresh actual BPE input-only experiment: exact invariants vs continuous chart.

Predeclared raw-source lexical splits, one observation/group in fit/cal/negative.
Hard support graph is a matched deterministic recoding control, not new
semantic information. No target label enters invariant acquisition.
"""
import argparse,json
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hmce.vsa2_projector.role_order_bpe import corpus,ASSETS
from ..hmce.vsa2_projector.experience import Witness
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from .bpe_experience_probe import make_rows,SEEDS

def probe(rows,arm,passive,hard=False):
    mode=arm+("-support" if hard else "-exact")
    def point(item):
        if item.view is None:return None
        a=np.asarray(item.view,dtype=np.float64)
        return tuple(map(float,a>=.90**4)) if hard else item.view
    def witness(item):return Witness(item.group,item.source_sha,mode,"mention",point(item))
    fit,cal,contrast=make_rows(rows,arm,passive)
    owner=InvariantAtlas("bpe-invariants","mention",mode)
    parts=tuple(tuple(witness(x) for x in part if point(x) is not None) for part in (fit,cal,contrast))
    a=owner.acquire(*parts,expected_digest=owner.digest())
    labels=defaultdict(set)
    for x in fit:
        if point(x) is None:continue
        r=a.read(point(x),"mention",mode)
        if r.status=="candidate_only":labels[r.space].add(x.type_id)
    mapping={i:next(iter(v)) for i,v in labels.items() if len(v)==1 and None not in v}
    def assess(part):
        out=Counter()
        for row in rows[part]:
            x=row[arm];known=x.type_id is not None;out["known" if known else "unknown"]+=1
            r=None if point(x) is None else a.read(point(x),"mention",mode)
            if r is None or r.status!="candidate_only" or r.space not in mapping:
                out["known_refused" if known else "unknown_refused"]+=1
            else:
                pred=mapping[r.space]
                out["correct" if known and pred==x.type_id else "wrong" if known else "unknown_accepted"]+=1
        return dict(out)
    return dict(mode=mode,passive_in_cal=passive,sources=len(a.records),unique_numeric_points=len(a.cells),
                supported=len(mapping),held=assess("test"),passive=assess("passive_test"))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);out=[]
    for seed in SEEDS:
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            rows,stats=corpus(core,seed)
            assert int(core.chemistry.tick)==int(core.moe_cortex.global_clock_tick)==0
        finally:core.close()
        for arm in ("topology","topology_shuffled"):
            for hard in (False,True):
                for passive in (False,True):
                    r=probe(rows,arm,passive,hard);r["seed"]=seed;out.append(r);print(seed,r,flush=True)
    a.out.write_text(json.dumps(dict(scope="detached actual BPE structural equivalence; no native learning",
                                     rows=out),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
