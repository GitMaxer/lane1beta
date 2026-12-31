"""Actual Flat input-only source-qualified conditional sense acquisition."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from .sense import SenseMemory,Evidence,Compiled,read,validate_lanes
from ..purple_vsa2_compositional_source_p113.native import capture,HELD_PAIRS,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10411,10417,10421)
DOMAINS={"contact":(" by phone"," over the telephone"),"naming":(" by name"," with a nickname"),
         "billing":(" on the invoice"," for the fee"),"legal":(" in court"," under the law"),
         "food":(" at dinner"," during the meal"),"reservation":(" at the hotel"," for the stay")}
CELLS=(("called","contact","call-contact"),("called","naming","call-name"),
       ("charged","billing","charge-bill"),("charged","legal","charge-accuse"),
       ("served","food","serve-meal"),("served","legal","serve-legal"),
       ("booked","reservation","book-reserve"),("booked","legal","book-custody"))
LEX=tuple(sorted({a for a,_,_ in CELLS}))

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    rows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","helped"),("Carol","David","greeted"),
                                  ("Erin","Frank","helped"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,w,t,j=capture(core,b,a,"was "+verb+" by",".")
        rows.append(Pair("grammar-"+str(i),h,j,segments(v,s)[1],segments(w,t)[1],0,1))
    G=fit(rows);L=Memory();D=Memory();S=Memory();M=SenseMemory()
    for i,verb in enumerate(LEX):
        for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
            _,v,s,h=capture(core,a,b,verb,".")
            L=L.write(Observation(h,f"lex-{i}-{j}","predicate",segments(v,s)[1],verb),expected_digest=L.digest)
    for i,(scope,suff) in enumerate(SCOPES.items()):
        for j,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
            _,v,s,h=capture(core,a,b,"met",suff)
            S=S.write(Observation(h,f"scope-{i}-{j}","scope",segments(v,s)[2],scope),expected_digest=S.digest)
    plain=next(r.view for r in S.rows if r.label=="plain")
    def domain_write(D,idx):
        for i,(label,markers) in enumerate(DOMAINS.items()):
            for j,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
                _,v,s,h=capture(core,a,b,"met",markers[idx]+".")
                post=segments(v,s)[2];assert post[-len(plain):]==plain
                D=D.write(Observation(h,f"domain-{idx}-{i}-{j}","predicate",post[:-len(plain)],label),expected_digest=D.digest)
        return D
    D=domain_write(D,0);oldD=D
    for i,(lex,domain,sense) in enumerate(CELLS):
        for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
            c=capture(core,a,b,lex,DOMAINS[domain][0]+".");_,v,s,h=c
            _,mid,post=segments(v,s)
            assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==domain
            M=M.write(Evidence(h,f"sense-{i}-{j}",lex,domain,sense),expected_digest=M.digest)
    D=domain_write(D,1)
    validate_lanes(G,L,D,S,M)
    stats={}
    class ExactFactor:
        # Equal-information direct factor reference must traverse actual
        # source parsing/role/context pins, not assume the held gold labels.
        def __init__(self,m):self.memory=m;self.pin="flat-"+m.digest
        def read(self,lex,domain):
            status,label=self.memory.support(lex,domain)
            return ("candidate_only",label) if status=="qualified" else (status,None)
    flat=ExactFactor(M)
    for width in (256,512):
        A=Compiled(M,width,seed);before=A.pin
        counts={k:Counter() for k in ("old","new_before","new_after","flat_factor","exact_full_frame","context_blind","wrong_scope","unknown","foreign_source","localized_conflict","restored","local_marker_revoked")}
        def apply(c,ctx,domain=D,comp=A,wrong_source=False):
            _,v,s,h=c;rec=ContextReceipt.from_observation(ctx,h,v,s)
            return read(G,L,domain,S,comp,v,s,rec,expected_source=("0"*64 if wrong_source else h),
                        expected_pins=(G.digest,L.digest,domain.digest,S.digest,comp.pin))
        def count(k,q,truth):
            assert not q.execution_permitted and not q.fact_authority
            if q.status=="candidate_only":
                counts[k]["correct" if (q.role,q.lexical,q.domain,q.scope,q.sense)==truth else "wrong"]+=1
            else:counts[k]["refused"]+=1
        for a,b in HELD_PAIRS:
            for lex,domain,sense in CELLS:
                for actor,mid in ((0,lex),(1,"was "+lex+" by")):
                    for scope,suff in SCOPES.items():
                        truth=(actor,lex,domain,scope,sense)
                        old=capture(core,a,b,mid,DOMAINS[domain][0]+suff)
                        new=capture(core,a,b,mid,DOMAINS[domain][1]+suff)
                        count("old",apply(old,scope),truth)
                        count("new_before",apply(new,scope,domain=oldD),truth)
                        count("new_after",apply(new,scope),truth)
                        # Strong factor oracle uses same admitted conditional
                        # witnesses, not the numerical M read; verify parity.
                        count("flat_factor",apply(new,scope,comp=flat),truth)
                        count("exact_full_frame",apply(new,scope,domain=oldD,comp=flat),truth)
                        assert len({r.sense for r in M.rows if r.lexical==lex})==2
                        counts["context_blind"]["refused"]+=1
                        q=apply(new,"imagined" if scope!="imagined" else "plain")
                        counts["wrong_scope"]["accepted" if q.status=="candidate_only" else "refused"]+=1
                        q=apply(new,scope,wrong_source=True)
                        counts["foreign_source"]["accepted" if q.status=="candidate_only" else "refused"]+=1
            for lex,mark in (("called",DOMAINS["billing"][0]),("charged",DOMAINS["food"][1]),
                             ("served"," during the festival"),("booked"," on the moon"),("called","")):
                q=apply(capture(core,a,b,lex,mark+"."),"plain")
                counts["unknown"]["accepted" if q.status=="candidate_only" else "refused"]+=1
        # Independently supplied explicit conflicting sense in one cell;
        # no rewrite of other lexical/domain cells.
        c=capture(core,"Una","Viktor","called",DOMAINS["contact"][0]+".")
        bad=Evidence(c[-1],"conflicting-sense","called","contact","call-name")
        M2=M.write(bad,expected_digest=M.digest);B=Compiled(M2,width,seed)
        assert B.theta==A.theta and B.pin!=A.pin
        M3=M2.revoke(bad.source,bad.revision,expected_digest=M2.digest);R=Compiled(M3,width,seed)
        assert R.theta==A.theta and np.array_equal(R.vector,A.vector)
        # Revoke just one of the source groups for newly learned contact alias.
        new_marker=next(r for r in D.rows if r.group=="domain-1-0-0")
        D2=D.revoke(new_marker.source,new_marker.revision,expected_digest=D.digest)
        for lex,domain,sense in CELLS:
            truth=(0,lex,domain,"plain",sense)
            c=capture(core,"Maximilian","Annalise",lex,DOMAINS[domain][1]+".")
            q=apply(c,"plain",comp=B)
            if (lex,domain)==("called","contact"):assert q.status=="conflict"
            else:assert q.status=="candidate_only" and q.sense==sense
            count("localized_conflict",q,truth);count("restored",apply(c,"plain",comp=R),truth)
            q=apply(c,"plain",domain=D2)
            if domain=="contact":assert q.status=="unknown_context"
            else:assert q.status=="candidate_only" and q.sense==sense
            count("local_marker_revoked",q,truth)
            # Other (old) marker for the same domain remains qualified.
            old=capture(core,"Maximilian","Annalise",lex,DOMAINS[domain][0]+".")
            assert apply(old,"plain",domain=D2).status=="candidate_only"
        assert A.pin==before
        stats[str(width)]=dict(theta=A.theta,memory_pin=A.pin,counts={k:dict(v) for k,v in counts.items()},
                              gate=all(counts[k].get("correct")==288 for k in ("old","new_after","flat_factor"))
                              and all(counts[k].get("refused")==288 for k in ("new_before","wrong_scope","foreign_source","exact_full_frame","context_blind"))
                              and counts["unknown"].get("refused")==30)
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,grammar=G.digest,lexical=L.digest,scope=S.digest,domain_before=oldD.digest,
                domain_after=D.digest,sense_memory=M.digest,widths=stats)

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
            print(seed,{w:(x["gate"],x["counts"]) for w,x in r["widths"].items()},flush=True)
            a.out.write_text(json.dumps(dict(scope="P124_actual_contextual_sense_factor",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
