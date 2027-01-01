"""Independent actual branch cold-restart, active versus dormant.
No serialized source authority from optional operator, no auto revival.
"""
from pathlib import Path
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import spec_bytes
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from .enrollment import initial_roster
from .packed import PackedLaw
from .consolidation import Guard
from .branch_bank import BranchManager,Bank
from .projected_law import ProjectedLaw
from .exchange import issue as law_issue
from .branch_checkpoint import capture,prepare,admit_dormant,cut
from .dormant import Dormant
from .roster_checkpoint import pack as pack_roster,unpack as unpack_roster
from ..purple_hkb_checkpoint_jan01.checkpoint import digest
from ..purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture
from .bench_consolidation import ops,member,make

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep,transport=False):
    w=World(seed);oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64];good=[s for s in w.fit if s.cell[0]==3][:40];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3];go,gn=older[:24],newer[:16];h0,h1=older[24:40],newer[16:32]
    require(tuple(map(len,(oldfit,oldcal,good,newcal,go,gn,h0,h1)))==(160,64,40,24,24,16,16,16),'predeclared metadata actual support')
    o=KnowledgeBody('projected-law-'+str(seed),sorted({i for s in oldfit+oldcal+good+newcal+h0+h1 for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,oldfit,(0,1,2),'old-fit');w.install(o,oldcal,(0,1,2),'old-cal');obs=make(o,seed,rep);g=obs.body
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'old actual source operator')
    old=PackedLaw.from_global(obs,global_law,initial_roster(obs,17));require(3 not in old.selection.support[0],'new scope absent in old')
    guard=KnowledgeBody('projection-guard-'+str(seed),sorted({i for s in go+gn for i in s.ids}),SCHEMA,deep_limit=4096);w.install(guard,go,(0,1,2),'guard-old');w.install(guard,gn,(0,1,2),'guard-new');gobs=make(guard,seed+1,'flat');og=Guard.make(gobs,tuple(sorted(map(member,go))),17);ng=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    ss=h0+h1;qs=tuple((request(s),17)for s in ss);q0=qs[:16]
    def write_old(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            before=o._atlas._state;n=len(o._journal);batch=seq[i:i+60];obs.write(batch);z=old.advance(before,g.transition);require(len(o._journal)-n==len(batch) and old.current(),'unrelated actual evidence')
    write_old(op for s in ss for op in prefix_ops(s));write_old(op for s in good for op in ops(s,'new-good-fit'));write_old(op for s in newcal for op in ops(s,'new-cal'))
    m=BranchManager(old);candidate=m.propose(tuple(sorted(old.members+tuple(map(member,good))+tuple(map(member,newcal)))),og,ng,seed+1,fit_budget=40,cal_budget=24);require(candidate.admissible,'actual independent guard')
    raw_bank,metrics=m.commit_branch(candidate,axis=0,categories=(3,));raw=raw_bank.new
    support=((3,),)+raw.selection.support[1:]
    projected,qual=timed(lambda:ProjectedLaw.from_packed(raw,support));p_bank=Bank(old,projected,0,(3,))
    require(raw.current()and projected.current()and projected.spec.audit()==np.prod([len(x)for x in support]),'exact whole declared scope')
    require(all(x['result']['status']=='outside_declared_projection_scope'for x in json.loads(law_issue(obs,projected,q0))['results']),'no global projection extrapolation')
    rows=[];b=p_bank if rep=='compact'else raw_bank
    def state(bank,exp):
        x=json.loads(bank.exchange(qs));r=x['results'];require(bank.verify(encode_for(x),qs),'current receiver')
        counts=tuple(sum(z['result']['status']=='hypothesis'for z in q)for q in (r[:16],r[16:]));require(counts==exp,'expected actual held counts')
        err=0.
        for q,z in zip(ss,r,strict=True):
            if z['result']['status']=='hypothesis':err=max(err,float(np.max(np.abs(np.asarray(z['result']['weights'])-q.states[3][17]))))
        require(err<1e-6,'independent held field')
        return x,err
    def encode_for(x):
        from ..hkb.contract import encode
        return encode(x)
    def refusal(fn):
        try:fn()
        except (ValueError,TypeError,KeyError):return True
        raise ValueError('unexpected unsafe recovery')
    def restart(name,exp):
        nonlocal b
        prior,err=state(b,exp);g=b.observer.body;sole,sm=timed(lambda:body_capture(g));cap,cm=timed(lambda:capture(b));n=len(g.owner._journal)
        require(refusal(lambda:prepare(cap.raw,expected_sha256='0'*64)),'external checkpoint version pin')
        if transport:
            packed,tpm=timed(lambda:pack_roster(cap.raw,expected_sha256=cap.sha256));(inner,ish),tum=timed(lambda:unpack_roster(packed,expected_sha256=digest(packed)));require((inner,ish)==(cap.raw,cap.sha256)and len(packed)<len(cap.raw),'exact lossless shared roster transport')
            info=dict(transport_bytes=len(packed),transport_increment_bytes=len(packed)-len(sole.raw),transport_saved_bytes=len(cap.raw)-len(packed),pack_ms=tpm,unpack_ms=tum)
        else:inner,ish=cap.raw,cap.sha256;info={}
        prep,pm=timed(lambda:prepare(inner,expected_sha256=ish));require(prep.body.owner.dumps()==g.owner.dumps()and prep.body._state()==g._state() and len(prep.body.owner._journal)==n,'exact cold source and geometry equality')
        require(refusal(lambda:prep.admit(ng,new_guard=og)),'wrong independent guard context must not admit')
        if exp[1]:require(refusal(lambda:prep.admit(og)),'active new cannot recover without independent current guard')
        fresh,am=timed(lambda:prep.admit(og,new_guard=ng if exp[1] else None));after,e=state(fresh,exp)
        require(refusal(lambda:prep.admit(og,new_guard=ng)),'consume prepared authority once')
        for u,v in zip(prior['results'],after['results'],strict=True):
            require(u['result']==v['result']and u['factual']==v['factual']and u['blue']==v['blue']and u['yellow']==v['yellow'],'semantic and source cold recovery parity')
            if u['model'] is not None:require(v['model']['serial']==u['model']['serial']+1,'fresh access handle serial')
        require((type(fresh.new)is Dormant)==(exp[1]==0),'exact active/dormant branch recovery')
        rows.append(dict(phase=name,source_cut=cut(g),body_bytes=len(sole.raw),container_bytes=len(cap.raw),increment_bytes=len(cap.raw)-len(sole.raw),body_capture_ms=sm,capture_ms=cm,prepare_ms=pm,admit_ms=am,hypotheses=exp,max_error=max(err,e),journal_actions=n,projected=rep=='compact',guard_required=True,one_source_journal=True,**info))
        b=fresh;Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');print(seed,rep,name,exp,rows[-1]['increment_bytes'],flush=True)
    restart('active_cold',(16,16));s=good[0];o=b.observer.owner
    z=b.write(tuple(Revoke(_receipt(p))for p,r in o._active.values() if r.event==s.tag+'-event-2'));require(b.old.current()and b.new.retired and z['mutations']==2,'source selected revoke')
    restart('retired_source_missing',(16,0));require(refusal(lambda:admit_dormant(b,ng)),'missing actual evidence cannot reactivate')
    z=b.write(tuple(Write(paired(s.tag+'-event-2','new-good-fit-'+x,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for x in ('red','blue')));require(b.old.current()and b.new.retired and z['mutations']==2,'actual source restore; no auto activation')
    restart('retired_source_restored',(16,0));require(refusal(lambda:admit_dormant(b,og)),'different actual independent guard cannot reactivate')
    t,ms=timed(lambda:admit_dormant(b,ng));state(b,(16,16));require(b.old.current()and b.new.current(),'explicit new current admission');rows.append(dict(phase='explicit_requalification',hypotheses=(16,16),admit_ms=ms,source_cut=cut(b.observer.body)))
    restart('requalified_cold',(16,16))
    return dict(seed=seed,rep=rep,fit_old=160,cal_old=64,new_fit=40,new_cal=24,old_guard=24,new_guard=16,held_old=16,held_new=16,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('branch_checkpoint_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
