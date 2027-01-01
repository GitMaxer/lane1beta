"""One authoritative source, independent old/new access branch.
Matched single merged operator same actual Spec/source as new branch,
no source re-write to compare withdrawal behavior.
"""
from pathlib import Path
import json,numpy as np,time
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_deep_law_jan01.models import spec_bytes
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops
from .enrollment import initial_roster
from .packed import PackedLaw
from .consolidation import Guard
from .branch_bank import BranchManager
from .exchange import issue as law_issue
from .bench_consolidation import ops,member,make

def run(seed,rep):
    w=World(seed);oldfit=[s for s in w.fit if s.cell[0]!=3][:160];oldcal=[s for s in w.cal if s.cell[0]!=3][:64];good=[s for s in w.fit if s.cell[0]==3][:40];newcal=[s for s in w.cal if s.cell[0]==3][:24]
    older=[s for s in w.held if s.cell[0]!=3];newer=[s for s in w.held if s.cell[0]==3];go,gn=older[:24],newer[:16];held_old,held_new=older[24:40],newer[16:32]
    require(tuple(map(len,(oldfit,oldcal,good,newcal,go,gn,held_old,held_new)))==(160,64,40,24,24,16,16,16),'predeclared independent actual source coordinates')
    train_members=oldfit+oldcal+good+newcal+held_old+held_new;guard_members=go+gn
    o=KnowledgeBody('branch-bank-'+str(seed),sorted({i for s in train_members for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,oldfit,(0,1,2),'old-fit');w.install(o,oldcal,(0,1,2),'old-cal');obs=make(o,seed,rep);g=obs.body
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'old actual source feature17')
    old=PackedLaw.from_global(obs,global_law,initial_roster(obs,17));require(3 not in old.selection.support[0],'new typed context not in old enrollment')
    gowner=KnowledgeBody('independent-branch-guard-'+str(seed),sorted({i for s in guard_members for i in s.ids}),SCHEMA,deep_limit=4096);w.install(gowner,go,(0,1,2),'guard-old');w.install(gowner,gn,(0,1,2),'guard-new');gobs=make(gowner,seed+1,'flat')
    gof=Guard.make(gobs,tuple(sorted(map(member,go))),17);gnf=Guard.make(gobs,tuple(sorted(map(member,gn))),17)
    samples=held_old+held_new;qs=tuple((request(s),17)for s in samples)
    def write_old(seq):
        seq=tuple(seq)
        for i in range(0,len(seq),60):
            before=o._atlas._state;n=len(o._journal);batch=seq[i:i+60];obs.write(batch);z=old.advance(before,g.transition);require(len(o._journal)-n==len(batch) and old.current()and z['status']=='same_enrolled_law','unrelated source continuity')
    write_old(op for s in samples for op in prefix_ops(s));write_old(op for s in good for op in ops(s,'new-good-fit'));write_old(op for s in newcal for op in ops(s,'new-cal'))
    before=json.loads(law_issue(obs,old,qs))['results'];require(sum(z['result']['status']=='hypothesis'for z in before[:16])==16 and all(z['result']['status']=='outside_fit_support'for z in before[16:]),'original independent old/new support')
    manager=BranchManager(old);p=manager.propose(tuple(sorted(old.members+tuple(map(member,good))+tuple(map(member,newcal)))),gof,gnf,seed+1,fit_budget=40,cal_budget=24);require(p.admissible,'actual independent guard admission')
    bank,metrics=manager.commit_branch(p,axis=0,categories=(3,));require(bank.old is old and old.current()and bank.new.current(),'previous capability preserved')
    # Matched default merged replacement uses exactly candidate Spec/selected
    # source but comparison handle never writes or replaces actual branch.
    merged=PackedLaw._build(obs,17,bank.new.members,bank.new.spec,bank.new.serial)
    rows=[];prior=None
    def step(name,exp,expmerged,change=None,require_old_exact=False):
        nonlocal prior
        raw=bank.exchange(qs);require(bank.verify(raw,qs),'actual exact branch receiver');x=json.loads(raw);r=x['results'];mc=json.loads(law_issue(obs,merged,qs))['results']
        a=tuple(sum(z['result']['status']=='hypothesis'for z in rr)for rr in (r[:16],r[16:]));b=tuple(sum(z['result']['status']=='hypothesis'for z in rr)for rr in (mc[:16],mc[16:]))
        require(a==exp and b==expmerged,'actual old/new branch/merged expected counts')
        require(all(y['selected_context']=='old'for y in r[:16])and all(y['selected_context']=='new'for y in r[16:]),'actual independent typed source routing')
        if require_old_exact:
            require(all(x['result']==y['result'] and x['model']==y['model']for x,y in zip(r[:16],before[:16],strict=True)),'prior old capability and response exact unchanged')
        err=max([float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))for s,z in zip(samples,r,strict=True)if z['result']['status']=='hypothesis']or[0])
        require(err<1e-6,'actual independent held field correct')
        rows.append(dict(phase=name,state=g._state(),branch_old=a[0],branch_new=a[1],merged_old=b[0],merged_new=b[1],max_error=err,old_current=bank.old.current(),new_current=bank.new.current(),merged_current=merged.current(),combined_model_bytes=spec_bytes(bank.old.spec)+spec_bytes(bank.new.spec),change=change))
        print(seed,rep,name,a,b,flush=True);Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n');prior=raw
    def write(ops):
        before=o._atlas._state;n=len(o._journal);z=bank.write(tuple(ops));a=merged.advance(before,g.transition);require(len(o._journal)-n==len(ops),'actual source mutation once for both branch and control')
        if prior is not None:require(not bank.verify(prior,qs),'stale source cut')
        return dict(branch=z,merged=a)
    step('explicit_branch_admitted',(16,16),(16,16),dict(metrics=metrics),True)
    # New-only selected source withdrawal: direct actual current source
    # invalidates new scope and merged control, old object remains current.
    s=good[0];rv=tuple(Revoke(_receipt(pin))for pin,r in o._active.values() if r.event==s.tag+'-event-2');z=write(rv)
    require(bank.old is old and old.current()and bank.new.retired and merged.retired,'selective new-dependent capability retirement')
    step('new_source_revoked',(16,0),(0,0),z,True)
    try:bank.confirm_new()
    except ValueError:pass
    else:raise ValueError('missing selected source branch requalified')
    # Real source reacquisition same actual prior head revision1.
    z=write(tuple(Write(paired(s.tag+'-event-2','new-good-fit-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=1),0)for grp in ('red','blue')))
    require(bank.old is old and old.current()and bank.new.retired and merged.retired,'old survives actual restoration; old new handles sticky retired')
    step('new_source_restored_no_auto_reissue',(16,0),(0,0),z,True)
    bank.confirm_new();merged=merged.requalify();require(bank.old is old and old.current(),'old handle continuity through explicit new requalification')
    step('new_explicit_requalify',(16,16),(16,16),require_old_exact=True)
    return dict(seed=seed,rep=rep,fit_old=160,cal_old=64,new_fit=40,new_cal=24,old_guard=24,new_guard=16,held_old=16,held_new=16,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('branch_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
