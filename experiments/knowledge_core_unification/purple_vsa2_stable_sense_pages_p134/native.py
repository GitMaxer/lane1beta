"""Actual BPE stable sense-page growth, global margin reserve."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_sense_pages_p133.pages import Paged
from .stable import Stable
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence,Compiled,read,validate_lanes
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10493,10499,10501,10507)
WORDS=("called","charged","served","booked","played","turned","passed","carried",
       "followed","opened","closed","pushed","pulled","raised","reached","moved",
       "watched","touched","asked","answered","claimed","tested","checked","matched",
       "visited","thanked","recognized","confirmed","encouraged","admired","noticed","remembered",
       "examined","reassured","welcomed","applauded","supported","accepted","rejected","observed",
       "measured","verified","recorded","reported","guided","directed","protected","selected")
DOMAINS={"d0":" by phone","d1":" in court","d2":" at dinner"}
HELD=(("Maximilian","Annalise"),("Zhi Wei","Genevieve"))
class ExactFactor:
    def __init__(self,m):self.memory=m;self.pin="flat-"+m.digest
    def read(self,lex,d):
        status,label=self.memory.support(lex,d)
        return ("candidate_only",label) if status=="qualified" else (status,None)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    rows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","helped"),("Carol","David","greeted"),
                                  ("Erin","Frank","helped"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,w,t,j=capture(core,b,a,"was "+verb+" by",".")
        rows.append(Pair("grammar-"+str(i),h,j,segments(v,s)[1],segments(w,t)[1],0,1))
    G=fit(rows);L=Memory();D=Memory();S=Memory();M=SenseMemory()
    for i,(label,suff) in enumerate((("plain","."),("reported"," according to a report."))):
        for j,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
            _,v,s,h=capture(core,a,b,"met",suff)
            S=S.write(Observation(h,f"scope-{i}-{j}","scope",segments(v,s)[2],label),expected_digest=S.digest)
    plain=next(r.view for r in S.rows if r.label=="plain")
    for i,(d,mark) in enumerate(DOMAINS.items()):
        for j,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
            _,v,s,h=capture(core,a,b,"met",mark+".")
            post=segments(v,s)[2];assert post[-len(plain):]==plain
            D=D.write(Observation(h,f"domain-{i}-{j}","predicate",post[:-len(plain)],d),expected_digest=D.digest)
    all_rows={};history={};last=0;reports=[];previous={}
    for load in (8,24,48):
        for i in range(last,load):
            lex=WORDS[i]
            for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
                _,v,s,h=capture(core,a,b,lex,".")
                L=L.write(Observation(h,f"lex-{i}-{j}","predicate",segments(v,s)[1],lex),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                sense=f"sense-{i}-{d}"
                for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
                    c=capture(core,a,b,lex,mark+".");_,v,s,h=c
                    _,mid,post=segments(v,s)
                    assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==d
                    M=M.write(Evidence(h,f"sense-{i}-{d}-{j}",lex,d,sense),expected_digest=M.digest)
                # Independent held source input, no learned sense from names.
                all_rows[lex,d]=tuple((capture(core,a,b,lex if r==0 else "was "+lex+" by",mark+"."),r,sense)
                                      for a,b in HELD for r in (0,1))
        validate_lanes(G,L,D,S,M);flat=ExactFactor(M);qualified=Counter();source_wrong=0
        # Resolve source input with strong equal-information exact factor.
        # The numerical read consumes each distinct qualified lexical-domain
        # address once, not repeated identical source-key evaluations.
        for key,rs in all_rows.items():
            for c,actor,sense in rs:
                _,v,s,h=c;rec=ContextReceipt.from_observation("plain",h,v,s)
                q=read(G,L,D,S,flat,v,s,rec,expected_source=h,
                       expected_pins=(G.digest,L.digest,D.digest,S.digest,flat.pin))
                if (q.status,q.role,q.lexical,q.domain,q.sense)==("candidate_only",actor,*key,sense):qualified[key]+=1
                else:source_wrong+=1
        assert not source_wrong and len(qualified)==load*3 and all(c==4 for c in qualified.values())
        # scope and unknown domain controls on independently observed held source.
        a,b=HELD[0];c=capture(core,a,b,WORDS[0],DOMAINS["d0"]+" according to a report.")
        _,v,s,h=c;rec=ContextReceipt.from_observation("reported",h,v,s)
        assert read(G,L,D,S,flat,v,s,rec,expected_source=h,expected_pins=(G.digest,L.digest,D.digest,S.digest,flat.pin)).status=="candidate_only"
        c=capture(core,a,b,WORDS[0]," on the moon.");_,v,s,h=c;rec=ContextReceipt.from_observation("plain",h,v,s)
        assert read(G,L,D,S,flat,v,s,rec,expected_source=h,expected_pins=(G.digest,L.digest,D.digest,S.digest,flat.pin)).status!="candidate_only"
        for width in (256,512):
            hashed=Paged(M,width,seed)
            for reserve in (False,True):
                mode="reserved" if reserve else "fixed"
                prior=previous.get((width,mode));page=Stable.compile(M,width,seed,reserve,prior)
                assert page.theta==hashed.theta
                if prior is not None:assert page.layout[:len(prior.layout)]==prior.layout
                counts=Counter();outcomes={}
                for a,d in qualified:
                    status,s=page.read(a,d);truth=M.support(a,d)[1]
                    tag="correct" if status=="candidate_only" and s==truth else "wrong" if status=="candidate_only" else "refused"
                    counts[tag]+=1;outcomes[a,d]=tag
                old=history.get((width,mode))
                retained=None if old is None else sum(outcomes[k]=="correct" for k,v in old.items() if v=="correct")
                old_correct=None if old is None else sum(v=="correct" for v in old.values())
                unchanged=None if prior is None else sum(a.pin==b.pin for a,b in zip(prior.pages,page.pages))
                oldpages=None if prior is None else len(prior.pages)
                previous[width,mode]=page;history[width,mode]=outcomes
                reports.append(dict(seed=seed,load=load,width=width,mode=mode,qualified_sources=sum(qualified.values()),distinct_keys=len(qualified),
                                    counts=dict(counts),old_retained=retained,old_previously_correct=old_correct,
                                    unchanged_pages=unchanged,old_pages=oldpages,allocation=page.allocation(),hash_allocation=hashed.allocation()))
                print(seed,load,width,mode,dict(counts),page.allocation(),retained,old_correct,flush=True)
        last=load
    # Conflict concentrated on one qualified address and restore numeric page.
    c=capture(core,"Una","Viktor",WORDS[0],DOMAINS["d0"]+".")
    bad=Evidence(c[-1],"conflicting","called","d0","sense-0-d1")
    m2=M.write(bad,expected_digest=M.digest);m3=m2.revoke(bad.source,bad.revision,expected_digest=m2.digest)
    controls={}
    for width in (256,512):
        for reserve in (False,True):
            mode="reserved" if reserve else "fixed"
            A=previous[width,mode];B=Stable.compile(m2,width,seed,reserve,A);R=Stable.compile(m3,width,seed,reserve,B)
            assert B.read(WORDS[0],"d0")[0]=="conflict"
            assert A.layout==B.layout==R.layout
            protected=0;restored=0
            for key in all_rows:
                if key!=(WORDS[0],"d0") and B.read(*key)==A.read(*key):protected+=1
                if R.read(*key)==A.read(*key):restored+=1
            controls[str(width)+"-"+mode]=dict(protected=protected,restored=restored,total=len(all_rows),conflict_refused=True)
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,rows=reports,controls=controls)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P134_actual_stable_sense_capacity",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
