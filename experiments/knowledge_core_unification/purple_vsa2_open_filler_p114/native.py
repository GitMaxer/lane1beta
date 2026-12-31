"""Actual Flat input-only new verb×object×scope combinations; no physical ticks."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .relation import Evidence,RelationMemory,read
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments,point
from ..purple_vsa2_compositional_source_p113.native import capture,HELD_PAIRS,SCOPES
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10253,10259,10271)
REL=(("transfer",("gave","to"),("received","from")),
     ("send",("sent","to"),("got","from")))
KNOWN=("a book","a card")
NEW=("an envelope","a handwritten note","a package","a small notebook")
FIT_NAMES=(("Alice","Bob"),("Carol","David"),("Erin","Frank"),("Grace","Henry"),
           ("Irene","Jack"),("Kate","Leo"),("Mary","Nina"),("Oscar","Paul"))
FILL_NAMES=(("Mara","Ellis"),("Niko","Jules"))

def experiment(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def objview(obj):
        ids=core.encode_text(obj)
        return tuple(point(core.get_vec64(t).detach().float().cpu().contiguous().numpy()) for t in ids)
    def evidence(relidx):
        relation,*frames=REL[relidx]
        rows=[]
        for role,(l,r) in enumerate(frames):
            for j,obj in enumerate(KNOWN):
                a,b=FIT_NAMES[4*relidx+2*role+j]
                c=capture(core,a,b,l+" "+obj+" "+r,".")
                _,v,s,h=c
                rows.append(Evidence(h,f"rel-{relidx}-{role}-{j}",relation,role,segments(v,s)[1],objview(obj)))
        return tuple(rows)
    oldrel=RelationMemory();oldrel=oldrel.write(evidence(0),expected_digest=oldrel.digest)
    newrel=oldrel.write(evidence(1),expected_digest=oldrel.digest)
    def anchor(m,obj,j):
        # Independent name/object-only source observation (not a role example).
        # Exact source view from actual Flat tokens of object mention.
        for i,(a,b) in enumerate(FILL_NAMES):
            _,v,sp,h=capture(core,a,b,obj,".")
            actual=segments(v,sp)[1]
            assert actual==objview(obj)
            row=Observation(h,f"filler-{j}-{i}","predicate",actual,obj)
            m=m.write(row,expected_digest=m.digest)
        return m
    M=Memory()
    for j,obj in enumerate(KNOWN):M=anchor(M,obj,j)
    for i,(scope,suff) in enumerate(SCOPES.items()):
        for j,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
            _,v,s,h=capture(core,a,b,"met",suff)
            M=M.write(Observation(h,f"scope-{i}-{j}","scope",segments(v,s)[2],scope),expected_digest=M.digest)
    old=M
    for j,obj in enumerate(NEW,len(KNOWN)):M=anchor(M,obj,j)
    stats={k:Counter() for k in ("old","rel_only","filler_only","both","protected_old","protected_after","wrong_scope","hard_unknown","new_rel_known_fill","old_rel_new_fill","flat_frame","flat_factor")}
    pins=[]
    def apply(r,m,c,scope):
        _,v,s,h=c;rec=ContextReceipt.from_observation(scope,h,v,s)
        return read(r,m,v,s,rec,expected_relation=r.digest,expected_anchor=m.digest,expected_source=h)
    def count(k,out,relation,actor,obj,scope,c):
        if out.status=="candidate_only":
            correct=(out.relation,out.actor,out.filler,out.scope)==(relation,actor,obj,scope)
            stats[k]["correct" if correct else "wrong"]+=1
            if correct:
                _,v,s,_=c
                assert out.block_sha==sha256(np.asarray(arrange_slots(v,s,actor),dtype="<f8").tobytes()).hexdigest()
        else:stats[k]["refused"]+=1
        assert not out.fact_authority and not out.execution_permitted
    for a,b in HELD_PAIRS[:4]:
        for relidx,(relation,*frames) in enumerate(REL):
            for actor,(l,r) in enumerate(frames):
                for obj in KNOWN+NEW:
                    for scope,suff in SCOPES.items():
                        c=capture(core,a,b,l+" "+obj+" "+r,suff)
                        base=apply(oldrel,old,c,scope)
                        after=apply(newrel,M,c,scope)
                        if relidx==0 and obj in KNOWN:
                            count("protected_old",base,relation,actor,obj,scope,c)
                            count("protected_after",after,relation,actor,obj,scope,c)
                            assert (base.relation,base.actor,base.filler,base.scope,base.block_sha)==(after.relation,after.actor,after.filler,after.scope,after.block_sha)
                        elif relidx==1 and obj in NEW:
                            for tag,rm,am in (("old",oldrel,old),("rel_only",newrel,old),("filler_only",oldrel,M),("both",newrel,M)):
                                count(tag,apply(rm,am,c,scope),relation,actor,obj,scope,c)
                        elif relidx==1 and obj in KNOWN:
                            count("new_rel_known_fill",apply(newrel,old,c,scope),relation,actor,obj,scope,c)
                        elif relidx==0 and obj in NEW:
                            count("old_rel_new_fill",apply(oldrel,M,c,scope),relation,actor,obj,scope,c)
                        # Exact full mid lookup from independently supplied
                        # witnesses: no unobserved filler/frame expansion.
                        _,v,sp,h=c;_,mid,post=segments(v,sp)
                        votes={(e.relation,e.actor) for e in newrel.evidence if e.mid==mid}
                        stats["flat_frame"]["correct" if votes=={(relation,actor)} and obj in KNOWN else "refused"]+=1
                        # Strong factor baseline directly enumerates the same
                        # known object anchors + source-supported wrappers.
                        candidates=set()
                        for pat in newrel.patterns():
                            for row in M.rows:
                                if row.kind=="predicate" and M.read("predicate",row.view)==row.label and pat.before+row.view+pat.after==mid:
                                    if M.read("scope",post)==scope:candidates.add((pat.relation,pat.actor,row.label))
                        assert candidates=={(after.relation,after.actor,after.filler)}
                        stats["flat_factor"]["exact"]+=1
                        wrong=apply(newrel,M,c,"imagined" if scope!="imagined" else "plain")
                        stats["wrong_scope"]["accepted" if wrong.status=="candidate_only" else "refused"]+=1
                        pins.append(c[3])
        for mid,suff,scope in (("kept a book from",".","plain"),("gave no book to",".","plain"),
                               ("gave a book from",".","plain"),("received a map from",".","plain"),
                               ("sent a book to"," in a simulation.","reported")):
            c=capture(core,a,b,mid,suff)
            q=apply(newrel,M,c,scope)
            stats["hard_unknown"]["accepted" if q.status=="candidate_only" else "refused"]+=1
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,clock=start,relation_before=oldrel.digest,relation_after=newrel.digest,
                filler_before=old.digest,filler_after=M.digest,patterns_before=len(oldrel.patterns()),
                patterns_after=len(newrel.patterns()),held_sources=len(set(pins)),counts={k:dict(v) for k,v in stats.items()})

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=experiment(core,seed);out[str(seed)]=r
            print(seed,r["counts"],flush=True)
            a.out.write_text(json.dumps(dict(scope="P114_actual_Flat_input_only_factorized_relation_filler",runtime=runtime,
                assets=ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
        finally:core.close()
if __name__=="__main__":main()
