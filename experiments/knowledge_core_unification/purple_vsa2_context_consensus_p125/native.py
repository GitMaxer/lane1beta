"""Actual BPE multi-context consensus with independent connective evidence."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from .training import training
from .multi import read_multi,Candidate
from ..purple_vsa2_context_sense_p124.native import DOMAINS,CELLS
from ..purple_vsa2_context_sense_p124.sense import Evidence,Compiled,read,validate_lanes
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10437,10439,10447)
HELD=(("Maia","Oskar"),("Valentina","Theodor"),("Amalia","Leander"),
      ("Sofia","Damian"),("Vera","Nikolai"),("Adriana","Tobias"))
REMOTE=(" from afar"," from a distance")

class ExactFactor:
    def __init__(self,m):self.memory=m;self.pin="flat-"+m.digest
    def read(self,lex,d):
        status,label=self.memory.support(lex,d)
        return ("candidate_only",label) if status=="qualified" else (status,None)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,plain=training(core)
    for i,mark in enumerate(REMOTE):
        for j,(a,b) in enumerate((("Elina","Karl"),("Fiona","Hugo"))):
            _,v,s,h=capture(core,a,b,"met",mark+".")
            post=segments(v,s)[2];assert post[-len(plain):]==plain
            D=D.write(Observation(h,f"remote-{i}-{j}","predicate",post[:-len(plain)],"remote"),expected_digest=D.digest)
    for j,(a,b) in enumerate((("Ida","Jan"),("Kira","Leo"))):
        c=capture(core,a,b,"called",REMOTE[0]+".");_,v,s,h=c
        _,mid,post=segments(v,s)
        assert L.read("predicate",mid)=="called" and D.read("predicate",post[:-len(plain)])=="remote"
        M=M.write(Evidence(h,f"remote-sense-{j}","called","remote","call-contact"),expected_digest=M.digest)
    validate_lanes(G,L,D,S,M)
    J=Memory()
    def connector_evidence(a,b,i):
        c=capture(core,a,b,"met",DOMAINS["contact"][0]+" and"+DOMAINS["contact"][1]+".")
        _,v,s,h=c;post=segments(v,s)[2][:-len(plain)]
        pairs=[]
        for r in D.rows:
            if r.label!="contact" or post[:len(r.view)]!=r.view:continue
            for other in D.rows:
                if other.label=="contact" and post[-len(other.view):]==other.view and len(post)>len(r.view)+len(other.view):
                    pairs.append(post[len(r.view):-len(other.view)])
        unique=set(pairs);assert len(unique)==1
        return Observation(h,f"join-{i}","predicate",next(iter(unique)),"and")
    for i,(a,b) in enumerate((("Sol","Rita"),("Yara","Uma"))):
        J=J.write(connector_evidence(a,b,i),expected_digest=J.digest)
    # exact alternate pair/scope combinations; no held source used for fit
    stats={}
    flat=ExactFactor(M)
    for width in (256,512):
        A=Compiled(M,width,seed)
        counts=Counter()
        def apply(c,ctx,comp=A,join=J):
            _,v,s,h=c
            if len(v)>32:return Candidate("input_limit")
            r=ContextReceipt.from_observation(ctx,h,v,s)
            return read_multi(G,L,D,S,join,comp,v,s,r,expected_source=h,
                           expected_pins=(G.digest,L.digest,D.digest,S.digest,join.digest,comp.pin))
        def single(c,ctx):
            _,v,s,h=c;r=ContextReceipt.from_observation(ctx,h,v,s)
            return read(G,L,D,S,A,v,s,r,expected_source=h,expected_pins=(G.digest,L.digest,D.digest,S.digest,A.pin))
        def check(c,ctx,actor,lex,ds,sense,tag):
            q=apply(c,ctx);f=apply(c,ctx,comp=flat)
            assert q==f and not q.execution_permitted and not q.fact_authority
            counts["flat_parity"]+=1
            if (q.status,q.role,q.lexical,q.domains,q.scope,q.sense)==("candidate_only",actor,lex,tuple(sorted(ds)),ctx,sense):
                counts[tag+"_correct"]+=1
            elif q.status=="candidate_only":counts[tag+"_wrong"]+=1
            else:counts[tag+"_refused"]+=1
            return q
        for a,b in HELD:
            for lex,dom,sense in CELLS:
                for actor,mid in ((0,lex),(1,"was "+lex+" by")):
                    for scope,suff in SCOPES.items():
                        m0,m1=DOMAINS[dom]
                        multi=capture(core,a,b,mid,m0+" and"+m1+suff)
                        q=check(multi,scope,actor,lex,(dom,),sense,"same_domain")
                        assert single(multi,scope).status!="candidate_only"
                        s=capture(core,a,b,mid,m0+suff)
                        ok=single(s,scope)
                        assert ok.status=="candidate_only" and q.sense==ok.sense
                        # Two raw markers same domain and arbitrary frequency
                        # do not change output or codebook M.
            for actor,mid in ((0,"called"),(1,"was called by")):
                for scope,suff in SCOPES.items():
                    for seq in ((DOMAINS["contact"][0],REMOTE[0]),(REMOTE[0],DOMAINS["contact"][0])):
                        c=capture(core,a,b,mid," and".join(seq)+suff)
                        check(c,scope,actor,"called",("contact","remote"),"call-contact","compatible")
            for lex,d1,d2 in (("called","contact","naming"),("charged","billing","legal"),
                              ("served","food","legal"),("booked","reservation","legal")):
                for actor,mid in ((0,lex),(1,"was "+lex+" by")):
                    for scope,suff in SCOPES.items():
                        seq=(DOMAINS[d1][0],DOMAINS[d1][1],DOMAINS[d2][0])
                        q=apply(capture(core,a,b,mid," and".join(seq)+suff),scope)
                        counts["contradiction_refused" if q.status=="sense_conflict" else "contradiction_other"]+=1
            for mark in (" by phone or by name"," by phone and during the festival",
                         " by phone and on the invoice"," not by phone"," by phone and"):
                q=apply(capture(core,a,b,"called",mark+"."),"plain")
                counts["unknown_refused" if q.status!="candidate_only" else "unknown_accepted"]+=1
            q=apply(capture(core,a,b,"called"," by phone and over the telephone."),"imagined")
            counts["wrong_scope_refused" if q.status=="scope_disagreement" else "scope_other"]+=1
        a,b=HELD[0]
        for n in (8,9):
            c=capture(core,a,b,"called"," and".join([DOMAINS["contact"][0]]*n)+".")
            q=apply(c,"plain")
            counts[f"repetition_{n}"]+=q.status=="candidate_only" if n==8 else q.status in ("unknown_or_ambiguous_context","input_limit")
            counts[f"repetition_{n}_tokens"]=len(c[1])
            counts[f"repetition_{n}_input_limit"]+=q.status=="input_limit"
        drop=J.revoke(J.rows[0].source,J.rows[0].revision,expected_digest=J.digest)
        c=capture(core,a,b,"called"," by phone and over the telephone.")
        d=capture(core,a,b,"called"," by phone.")
        assert apply(c,"plain",join=drop).status!="candidate_only"
        assert apply(d,"plain",join=drop).status=="candidate_only"
        r=connector_evidence("Vanya","Willa",2)
        restored=drop.write(r,expected_digest=drop.digest)
        assert apply(c,"plain",join=restored).status=="candidate_only"
        counts["connector_lifecycle"]=1
        stats[str(width)]=dict(theta=A.theta,memory_pin=A.pin,counts=dict(counts),
                              gate=counts["same_domain_correct"]==288 and counts["compatible_correct"]==72
                              and counts["contradiction_refused"]==144 and counts["unknown_refused"]==30
                              and counts["wrong_scope_refused"]==6 and counts["repetition_8"]==1 and counts["repetition_9"]==1)
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,widths=stats,connector=J.digest,domain=D.digest,sense_memory=M.digest)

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
            r=trial(core,seed);out[str(seed)]=r
            print(seed,r["widths"],flush=True)
            a.out.write_text(json.dumps(dict(scope="P125_actual_multi_context_consensus",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
