"""Actual two independently enrolled context operators with overlapping domain.
Only exclusive fit/cal/guards. Unseen overlap is ambiguous, not one fact.
Actual target observation takes precedence; revoke one training branch does
not implicitly disambiguate remaining overlapping hypotheses.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,qualify,alpha_of
from ..purple_hkb_deep_law_jan01.models import select,spec_bytes
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .enrollment import selected,PACK_BUILD_WORKSPACE
from .packed import PackedLaw
from .consolidation import Guard
from .region_bank import Region
from .overlap_registry import OverlapRegistry
from .bench_consolidation import ops,member,make

def run(seed,rep):
    start=time.perf_counter();w=World(seed);A=Region(((0,(0,1,2)),(1,(0,1,2))));B=Region(((0,(1,2,3)),(1,(1,2,3))));regions=(A,B)
    def area(s):return (A.contains(s.cell),B.contains(s.cell))
    def authored(s,i):
        x=np.asarray(s.states[2][17]);a=alpha_of(x,s.states[3][17]);require(a is not None,'authored baseline field');z=a+(.06 if i==0 else -.06);require(0<z<1,'authored bounded field');v=dict(s.states[3]);v[17]=tuple(map(float,(1-z)*x+z*np.roll(x,1)));return replace(s,states=(*s.states[:3],v))
    def exclusive(i,ls):return [authored(s,i)for s in ls if area(s)==((True,False)if i==0 else(False,True))]
    af,ac,bf,bc=exclusive(0,w.fit),exclusive(0,w.cal),exclusive(1,w.fit),exclusive(1,w.cal);ha,hb=exclusive(0,w.held),exclusive(1,w.held);go,gn,h0,h1=ha[:20],hb[:20],ha[20:32],hb[20:32];hov=[s for s in w.held if area(s)==(True,True)][:12];hout=[s for s in w.held if area(s)==(False,False)][:8]
    require(min(map(len,(af,bf)))>=70 and min(map(len,(ac,bc)))>=24 and tuple(map(len,(go,gn,h0,h1,hov,hout)))==(20,20,12,12,12,8),'locked adequate source metadata')
    ss=h0+h1+hov+hout;src=KnowledgeBody('overlap-'+str(seed),sorted({i for s in af+ac+bf+bc+ss for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,af,(0,1,2),'A-fit');w.install(src,ac,(0,1,2),'A-cal');obs=make(src,seed,rep);g=obs.body
    def model(fit,cal):
        m=tuple(sorted(map(member,fit+cal)));q,d=selected(obs,17,m,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);x,y=d['fit'];a,b=d['validate'];s,p=select('rule',x,y,a,b,seed,byte_cap=4096);require(s is not None and p['admitted'],'actual source qualified local model');return PackedLaw._build(obs,17,m,s),p
    a,ap=model(af,ac);guard=KnowledgeBody('overlap-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,go,(0,1,2),'A-guard');w.install(guard,gn,(0,1,2),'B-guard');gobs=make(guard,seed+1,'flat');ga=Guard.make(gobs,tuple(sorted(map(member,go))),17);gb=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    truth=KnowledgeBody('overlap-held-truth-'+str(seed),sorted({i for s in h0+h1 for i in s.ids}),SCHEMA,deep_limit=4096);w.install(truth,h0+h1,(2,),'independent-actual-target');ys=[]
    for s in h0+h1:
        q=qualify(truth,member(s));require(q is not None and 17 in q.after,'actual held truth target');ys.append(np.asarray(q.after[17][1]))
    def unrelated(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            prev=src._atlas._state;n=len(src._journal);batch=seq[i:i+60];obs.write(batch);a.advance(prev,g.transition);require(len(src._journal)==n+len(batch)and a.current(),'one real unrelated source batch')
    unrelated(op for s in ss for op in prefix_ops(s));unrelated(op for s in bf for op in ops(s,'B-fit'));unrelated(op for s in bc for op in ops(s,'B-cal'));b,bp=model(bf,bc);reg,metrics=OverlapRegistry.admit((a,b),regions,(ga,gb));qs=tuple((request(s),17)for s in ss);rows=[];prior=None;old=None
    def step(name,exp):
        nonlocal prior,old
        t=time.perf_counter();raw=reg.exchange(qs);ms=(time.perf_counter()-t)*1000;require(reg.verify(raw,qs),'actual complete current receiver');x=json.loads(raw)['results'];counts=tuple(sum(z['status']==s for z in x)for s in ('hypothesis','ambiguous_regions','ambiguous_regions_with_unqualified_candidate','observed_fact','outside_declared_regions','stale_or_unqualified_enrollment'));require(counts==exp,'declared context outcome counts')
        for k,z in enumerate(x[:24]):
            if z['status']=='hypothesis':require(np.max(np.abs(np.asarray(z['chosen']['result']['weights'])-ys[k]))<1e-6,'actual independent exclusive target parity')
        if old is None:old=x[:12]
        else:require(x[:12]==old,'unchanged exclusive old source/model proof')
        sep=[]
        for j,z in enumerate(x[24:36]):
            if z['status']=='ambiguous_regions':
                require(z['chosen']is None and len(z['candidates'])==2 and all(c['status']=='hypothesis'for c in z['candidates']),'distinct hypotheses not averaged');p,q=[np.asarray(c['evidence']['result']['weights'])for c in z['candidates']];sep.append(float(np.max(np.abs(p-q))))
            elif z['status']=='ambiguous_regions_with_unqualified_candidate':require(z['chosen']is None and len(z['candidates'])==2,'retirement is not disambiguation')
            elif z['status']=='observed_fact':require(z['chosen']['result']['status']=='observed_fact'and not z['candidates'],'actual observed target supersedes both hypotheses')
        if sep:require(min(sep)>1e-3,'actual incompatible hypothesis fields kept separate')
        require(all(z['chosen']is None and not z['candidates']for z in x[36:]),'outside scope no hypothesis')
        rows.append(dict(phase=name,state=g._state(),hypothesis=counts[0],ambiguous=counts[1],ambiguous_with_unqualified=counts[2],observed=counts[3],outside=counts[4],retired_exclusive=counts[5],min_ambiguity_separation=min(sep)if sep else None,ms=ms));prior=raw;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,counts,flush=True)
    def write(batch):
        n=len(src._journal);z=reg.write(tuple(batch));require(z['mutations']==len(batch)and len(src._journal)==n+len(batch)and not reg.verify(prior,qs),'one source CAS and stale proof');return z
    step('two_actual_regions_overlap',(24,12,0,0,8,0))
    # Genuine external actual measurement (chosen source author A for these
    # two instances); independent target receipts—not latent winner selection.
    exposed=[authored(s,0)for s in hov[:2]];write(tuple(Write(paired(s.tag+'-event-2','new-observed-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for s in exposed for x in ('red','blue')));require(all(z.current()for z in reg.laws),'unrelated actual new observed source target');step('two_overlap_actual_observed',(24,10,0,2,8,0))
    s=bf[0];write(tuple(Revoke(_receipt(p))for p,z in src._active.values() if z.event==s.tag+'-event-2'));require(reg.laws[0].current()and reg.laws[1].retired,'actual local selected revoke');step('B_retired_overlap_not_resolved',(12,0,10,2,8,12))
    write(tuple(Write(paired(s.tag+'-event-2','B-fit-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for x in ('red','blue')));require(reg.laws[0].current()and reg.laws[1].retired,'source restore not automatic');step('B_source_restored_no_auto',(12,0,10,2,8,12));reg.confirm(1,gb);step('B_explicit_requalification',(24,10,0,2,8,0))
    return dict(seed=seed,rep=rep,fitA=len(af),calA=len(ac),fitB=len(bf),calB=len(bc),guardA=len(go),guardB=len(gn),held_exclusive=24,held_ambiguous=12,held_outside=8,model_bytes=sum(spec_bytes(l.spec)for l in reg.laws),guards=metrics,rows=rows,elapsed_ms=(time.perf_counter()-start)*1000)
if __name__=='__main__':
    import sys
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287761,'flat'),(287763,'compact'))
    for seed,rep in pairs:
        x=run(seed,rep);Path('overlap_registry_'+str(seed)+'.json').write_text(json.dumps(x,indent=2)+'\n')
