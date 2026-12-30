"""Actual BPE source-disjoint input-only geometry acquisition in ExperienceCore.

Only one observation per lexical group enters geometry fit/cal/contrast. Labels
are not supplied to VASA; they are used after acquisition to name pure fit charts
and score held structural mention types. HKB lab annotations are external
authored measurements, not semantic facts inferred by the system.
"""
from __future__ import annotations
import argparse,json
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.contract import SPATIAL_EVENT
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_order_bpe import corpus,ASSETS
from ..hmce.vsa2_projector.semantic_atlas import Policy
from ..hmce.vsa2_projector.experience import DiscoveryPolicy
from .experience_core import Experience,ExperienceCore

SEEDS=(9001,9011,9013)
SCOPE="bpe-laboratory"
CONTEXT="mention-structure"
ARMS=("stock_native","ordered","topology","topology_shuffled")
# Fixed before held inspection; small independent-group panel, not general NLP.
POLICY=Policy(min_fit=6,min_cal=4,min_negative=6,coverage=.8,false_accept=0.)
DISCOVERY=DiscoveryPolicy(neighbors=3,density_scale=1.35)

def make_rows(rows,arm,passive_cal):
    def group(part):
        result=defaultdict(list)
        for row in rows[part]:result[row[arm].group].append(row[arm])
        return [v for k,v in sorted(result.items(),key=lambda z:int(z[0].split(":")[-1]))]
    fit=[v[i%3] for i,v in enumerate(group("fit"))]
    c=group("cal")
    cal=[v[i%3] for i,v in enumerate(c[:18])]
    if passive_cal:negative=[v[i%2] for i,v in enumerate(group("passive_cal")[18:])]
    else:negative=[v[3+i%3] for i,v in enumerate(c[18:])]
    return fit,cal,negative

def experience(item,arm):
    # Archive text SHA remains part of the source identity; geometry receives
    # only the observed numeric token feature. No target identity is transmitted.
    vals={} if item.type_id is None else {"core":vertex(int(item.type_id.split("-")[-1]))}
    levels={} if item.type_id is None else {"core":int(item.type_id.split("-")[-1])}
    packet=event("input-"+item.source_sha,item.group,"subject","sense","sensor",
        source="raw-"+item.source_sha,scope=SCOPE,context=CONTEXT,time=0,
        partition="fit",version=SPATIAL_EVENT,before={},after=vals,
        before_levels={},after_levels=levels)
    return Experience(packet,arm,item.view)

def evaluate(rows,arm,passive_cal):
    fit,cal,negative=make_rows(rows,arm,passive_cal)
    body=KnowledgeBody("bpe-lab",["subject","sensor"],{"sense":("agent","patient")})
    owner=ExperienceCore(body,"bpe-input",scope=SCOPE,policy=POLICY)
    parts=tuple(tuple(experience(x,arm) for x in part if x.view is not None)
                for part in (fit,cal,negative))
    result=owner.acquire(CONTEXT,arm,*parts,policy=DISCOVERY,expected_digest=owner.digest())
    atlas,_=owner.views()
    votes=defaultdict(set)
    for x in fit:
        if x.view is None:continue
        route=atlas.route(x.view,CONTEXT)
        if route.status=="routed":votes[route.candidates[0].chart].add(x.type_id)
    mapping={k:next(iter(v)) for k,v in votes.items() if len(v)==1 and None not in v}
    def assess(part):
        out=Counter()
        for row in rows[part]:
            x=row[arm];known=x.type_id is not None
            out["known" if known else "unknown"]+=1
            g=None if x.view is None else atlas.route(x.view,CONTEXT)
            if g is None or g.status!="routed" or g.candidates[0].chart not in mapping:
                out["known_refused" if known else "unknown_refused"]+=1
            else:
                pred=mapping[g.candidates[0].chart]
                out["correct" if known and pred==x.type_id else "wrong" if known else "unknown_accepted"]+=1
        return dict(out)
    return dict(arm=arm,passive_in_cal=passive_cal,geometry=result["geometry_changed"],
                charts=len(atlas.active()),mapped=len(mapping),fact_writes=result["fact_writes"],
                fit_cal_contrast=[len(p) for p in parts],discovery=result["geometry"],
                held=assess("test"),passive=assess("passive_test"))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);out=[]
    for seed in a.seeds:
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            before=clock();rows,stats=corpus(core,seed);assert clock()==before==(0,0)
        finally:core.close()
        for arm in ARMS:
            for passive in (False,True):
                try:r=evaluate(rows,arm,passive)
                except (ValueError,RuntimeError) as e:
                    r=dict(arm=arm,passive_in_cal=passive,refused=str(e))
                r["seed"]=seed;out.append(r);print(seed,arm,passive,r.get("charts"),r.get("held",r.get("refused")),flush=True)
    a.out.write_text(json.dumps(dict(scope="actual BPE input-only unlabeled geometric acquisition; no native learning or general semantics",
                         rows=out),sort_keys=True,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
