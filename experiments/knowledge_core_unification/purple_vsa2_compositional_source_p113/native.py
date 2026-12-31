"""Actual Flat input-only source composition, no physical ticks."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .composition import Pair,Observation,Memory,fit,read,segments
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10231,10243,10247)
OLD=("greeted","helped","noticed")
NEW=("applauded","reassured","examined","welcomed")
WRAPPERS=(("was","by"),("had been","by"))
SCOPES={"plain":".","reported":" according to a report.","imagined":" in a dream."}
# Group-disjoint name pairs (actual may split into multiple BPE tokens).
TRAIN=("Alice Bob","Carol Dave","Erin Frank","Grace Henry","Irene Jack","Kate Leo",
       "Mary Nina","Oscar Paul","Quinn Rose","Sam Tina","Uma Victor","Wendy Xavier")
WITNESS=("Mara Ellis","Niko Jules","Ari Emil","Noa Omar","Mina Lena","Vera Nils",
         "Ada Hana","Dara Miro","Bo Zoe","Eli Rui","Tara Lio","Sara Anne",
         "Jean Max","Flo Eva","Uma Vik","Jan Bea","Finn Nell","Ivo Carlo")
HELD=("Maximilian Annalise","Isabella Theodore","Zhi Wei","Alessandro Genevieve",
      "Samantha Frederick","Cassandra Benjamin")
# Multi-word names intentionally allocated as separate observed strings.
HELD_PAIRS=(("Maximilian","Annalise"),("Isabella","Theodore"),("Zhi Wei","Genevieve"),
            ("Alessandro","Samantha"),("Frederick","Cassandra"),("Benjamin","Seraphina"))

def capture(core,a,b,mid,suffix):
    text=f"{a} {mid} {b}{suffix}"
    ids=tuple(core.encode_text(text));aa=tuple(core.encode_text(a));bb=tuple(core.encode_text(b))
    def find(s):
        hits=[i for i in range(len(ids)-len(s)+1) if ids[i:i+len(s)]==s]
        if len(hits)!=1:raise ValueError("ambiguous mention boundary")
        return hits[0],hits[0]+len(s)
    spans=(find(aa),find(bb))
    if spans[0][0]>spans[1][0]:raise ValueError("source order")
    v=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
    return text,v,spans,sha256(text.encode()).hexdigest()

def main_run(core,seed):
    def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
    start=clocks()
    p=[];counter=0;full_old=set();full_new=set()
    for verb in OLD:
        for left,right in WRAPPERS:
            for rep in range(2):
                a,b=TRAIN[counter].split();counter+=1
                _,va,sa,ha=capture(core,a,b,verb,".")
                _,vb,sb,hb=capture(core,b,a,f"{left} {verb} {right}",".")
                ma=segments(va,sa);mb=segments(vb,sb)
                p.append(Pair(f"fit-{counter}",ha,hb,ma[1],mb[1],0,1))
                full_old.update(((ma[1],ma[2],0,verb,"plain"),(mb[1],mb[2],1,verb,"plain")))
    G=fit(p)
    assert len(G.rules)==3
    M=Memory()
    def acquire(m,a,b,verb,suffix,kind,label,group):
        text,v,s,h=capture(core,a,b,verb,suffix)
        _,mid,post=segments(v,s)
        row=Observation(h,group,kind,mid if kind=="predicate" else post,label)
        return m.write(row,expected_digest=m.digest),mid,post
    for i,verb in enumerate(OLD):
        for j in range(2):
            a,b=WITNESS[2*i+j].split()
            M,mid,post=acquire(M,a,b,verb,".","predicate",verb,f"old-predicate-{i}-{j}")
            full_old.add((mid,post,0,verb,"plain"))
    for i,(label,suff) in enumerate(SCOPES.items()):
        for j in range(2):
            a,b=WITNESS[6+2*i+j].split()
            verbose=OLD[(i+j)%3]
            M,mid,post=acquire(M,a,b,verbose,suff,"scope",label,f"scope-{i}-{j}")
            full_old.add((mid,post,0,verbose,label))
        if i==0:plain_only=M
    old=M;full_new.update(full_old)
    for i,verb in enumerate(NEW):
        for j in range(2):
            # independent active-only new predicate observations.
            a,b=(("Arthur","Audrey"),("Blake","Brianna"))[j]
            M,mid,post=acquire(M,a,b,verb,".","predicate",verb,f"new-predicate-{i}-{j}")
            full_new.add((mid,post,0,verb,"plain"))
    assert M.digest!=old.digest
    def apply(m,c,requested):
        _,v,s,h=c
        # The independently observed scope tag is externally supplied on this panel.
        rec=ContextReceipt.from_observation(requested,h,v,s)
        return read(G,m,v,s,rec,expected_grammar=G.digest,
                    expected_memory=m.digest,expected_source=h)
    stats={k:Counter() for k in ("before","after","known_before","known_after","wrong_scope","hard_unknown","exact_frame_old","exact_frame_new","flat_factor_parity","inferred_source","foreign_source","scope_before","scope_after")}
    pins=[]
    def count(k,out,verb,scope,actor,c):
        if out.status=="candidate_only":
            correct=(out.role,out.predicate,out.scope)==(actor,verb,scope)
            stats[k]["correct" if correct else "wrong"]+=1
            if correct:
                _,v,s,_=c
                ref=sha256(np.asarray(arrange_slots(v,s,actor),dtype="<f8").tobytes()).hexdigest()
                assert ref==out.vector_sha
        else:stats[k]["refused"]+=1
        assert not out.fact_authority and not out.execution_permitted
    for a,b in HELD_PAIRS:
        for verb in OLD+NEW:
            for scope,suffix in SCOPES.items():
                for actor,mid in ((0,verb),(1,"had been "+verb+" by")):
                    c=capture(core,a,b,mid,suffix)
                    x,y=apply(old,c,scope),apply(M,c,scope)
                    pref="known_" if verb in OLD else ""
                    count(pref+"before",x,verb,scope,actor,c)
                    count(pref+"after",y,verb,scope,actor,c)
                    if verb in OLD:assert (x.role,x.predicate,x.scope,x.vector_sha)==(y.role,y.predicate,y.scope,y.vector_sha)
                    if verb in OLD:
                        scoped=apply(plain_only,c,scope)
                        count("scope_before",scoped,verb,scope,actor,c)
                        count("scope_after",x,verb,scope,actor,c)
                        if scope=="plain":
                            assert (scoped.role,scoped.predicate,scoped.scope,scoped.vector_sha)==(x.role,x.predicate,x.scope,x.vector_sha)
                    _,v,sp,h=c;_,mid,post=segments(v,sp)
                    for tag,table in (("exact_frame_old",full_old),("exact_frame_new",full_new)):
                        matches={(a,p,sc) for mm,pp,a,p,sc in table if mm==mid and pp==post}
                        stats[tag]["correct" if matches=={(actor,verb,scope)} else "wrong" if matches else "refused"]+=1
                    # Exact flat factor comparator: enumerate known predicate
                    # view/voice wrapper combinations with the same scope view.
                    # It does not construct role-block geometry.
                    candidates=set()
                    for rule in G.rules:
                        for row in M.rows:
                            if row.kind=="predicate" and M.read("predicate",row.view)==row.label and rule.before+row.view+rule.after==mid:
                                if M.read("scope",post)==scope:candidates.add((rule.actor,row.label,scope))
                    assert candidates=={(y.role,y.predicate,y.scope)}
                    stats["flat_factor_parity"]["exact"]+=1
                    inferred=ContextReceipt.from_observation(scope,h,v,sp,origin="inferred")
                    reject=read(G,M,v,sp,inferred,expected_grammar=G.digest,expected_memory=M.digest,expected_source=h)
                    assert reject.status=="independent_context_required"
                    stats["inferred_source"]["refused"]+=1
                    observed=ContextReceipt.from_observation(scope,h,v,sp)
                    reject=read(G,M,v,sp,observed,expected_grammar=G.digest,expected_memory=M.digest,expected_source="0"*64)
                    assert reject.status=="independent_context_required"
                    stats["foreign_source"]["refused"]+=1
                    bad=apply(M,c,"imagined" if scope!="imagined" else "plain")
                    stats["wrong_scope"]["accepted" if bad.status=="candidate_only" else "refused"]+=1
                    pins.append(c[3])
        for mid,suff,scope in (("was standing by",".","plain"),("had not been greeted by",".","plain"),
                               ("by greeted had been",".","plain"),("thanked",".","plain"),
                               ("greeted"," in a simulation.","reported")):
            c=capture(core,a,b,mid,suff)
            r=apply(M,c,scope)
            stats["hard_unknown"]["accepted" if r.status=="candidate_only" else "refused"]+=1
    # Exact held new combinations (verb learned only in active/plain source)
    # are not present in the full-frame lookup. Strong exact factor baseline
    # has the same typed information and gives the same role assignment.
    assert clocks()==start
    return dict(seed=seed,clocks=start,physical_ticks=0,grammar_pin=G.digest,M_before=old.digest,M_after=M.digest,
                counts={k:dict(v) for k,v in stats.items()},held_source_count=len(set(pins)),rules=len(G.rules),
                known_predicates=len(OLD),acquired_predicates=len(NEW))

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
            r=main_run(core,seed);out[str(seed)]=r
            print(seed,r["counts"],flush=True)
            a.out.write_text(json.dumps(dict(scope="P113_actual_Flat_input_only_factorized_compositions",runtime=runtime,
                assets=ASSETS,torch=torch.__version__,seeds=out),indent=2,sort_keys=True)+"\n")
        finally:core.close()
if __name__=="__main__":main()
