"""Fresh actual observed source and immutable training enrollment.
Compare complete-source TapeLaw same frozen operator vs explicit scope.
Neither sees held target labels before factual acquisition.
"""
from pathlib import Path
from dataclasses import replace
import time,json,numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody,_receipt,_id
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import train,admit
from ..purple_hkb_deep_law_jan01.models import errors
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_shared_law_jan01.benchmark import prefix_ops,target_ops
from ..purple_shared_law_jan01.adversary import full_fit
from ..purple_shared_law_jan01.exchange import issue as baseline
from .enrollment import Law,initial_roster
from .exchange import issue,verify

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep,strong=False,hard=False):
    w=World(seed);fit=224;cal=80;samples=w.held[:16];extras=w.fit[fit:fit+4]
    o=KnowledgeBody('explicit-enrollment-'+str(seed),[i for s in w.fit[:fit+4]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');PersistentAtlas.attach(o)
    (g,obs),boot=timed(lambda:make(o,seed,rep))
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,));global_law=chosen.get(17);require(global_law is not None,'fresh actual law qualification')
    law,initial_ms=timed(lambda:Law.from_global(obs,global_law,initial_roster(obs,17)))
    if hard:
        # External forged selected Tape map with an unchanged actual source
        # and old root/token must not qualify a new enrolled model.
        k=law.members[0];old_chain=obs.tape._chains[k];v=list(old_chain.alphas);v[1]=.123 if v[1]!=.123 else .456
        before=o._atlas._state;obs.tape._chains[k]=replace(old_chain,alphas=tuple(v))
        try:
            require(global_law.current(),'old API deceptive global current')
            try:Law.from_global(obs,global_law,law.members)
            except ValueError:pass
            else:raise ValueError('forged enrolled current Tape map accepted')
        finally:obs.tape._chains[k]=old_chain
        require(o._atlas._state is before and law.audit()['members']==fit+cal,'forged source map changed actual authority')
    qs=tuple((request(s),17)for s in samples);rows=[];prior=None;keep_digest=law.digest
    def step(name,exp_scoped,exp_global,change=None,partial=None):
        nonlocal prior
        raw,ms=timed(lambda:issue(obs,law,qs));ref,base_ms=timed(lambda:baseline(obs,global_law,qs));ok,vm=timed(lambda:verify(raw,obs,law,qs));require(ok,'exact scoped actual source receiver')
        x=json.loads(raw);y=json.loads(ref);rs=x['results'];bs=y['results'];a=sum(z['result']['status']=='hypothesis'for z in rs);b=sum(z['result']['status']=='hypothesis'for z in bs)
        print(seed,rep,name,a,b,law.source_current(),global_law.current(),flush=True)
        require((a,b)==(exp_scoped,exp_global),'expected actual scoped/global response counts')
        if partial is not None:require(rs[0]['result']['status']==partial and bs[0]['result']['status']==partial,'actual target factual/tombstone precedence')
        err=0.;n=0
        for s,z,z0 in zip(samples,rs,bs,strict=True):
            r=z['result'];r0=z0['result']
            if r['status']=='hypothesis':
                n+=1;err=max(err,float(np.max(np.abs(np.asarray(r['weights'])-s.states[3][17]))))
                if r0['status']=='hypothesis':require(r['weights']==r0['weights'] and r['alpha']==r0['alpha'] and r['source_pins']==r0['source_pins'],'same operator global and scoped numeric/source parity')
        require(err<1e-6,'held independent field numerical error')
        state=g._state();rows.append(dict(phase=name,state=state,scoped=a,global_control=b,near_max=err,scoped_status=[z['result']['status']for z in rs],global_status=[z['result']['status']for z in bs],law_digest=law.digest,global_current=global_law.current(),issue_ms=ms,verify_ms=vm,control_ms=base_ms,change=change,audit=law.audit()if law.source_current()else None))
        Path('partial_'+str(seed)+'.json').write_text(json.dumps(rows,indent=2)+'\n')
        prior=raw
    def mutate(ops):
        nonlocal prior
        before=o._atlas._state;n=len(o._journal);change=obs.write(tuple(ops));r,advance_ms=timed(lambda:law.advance(before,g.transition));require(len(o._journal)-n==len(ops),'source once')
        if prior is not None:require(not verify(prior,obs,law,qs),'stale source cut incorrectly verified')
        return dict(source_status=change[0].status,mutations=len(ops),selected=r,advance_ms=advance_ms)
    def strong_control(expected):
        if not strong:return
        # Same fixed global Spec, current entire global feature Tape. This
        # is explicit current independent calibration, not auto-revival.
        def re_admit():
            data,groups=obs.tape.arrays(17);fx,fy=data['fit'];cx,cy=data['validate'];mae,worst=errors(law.spec,cx,cy)
            support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
            return admit(obs.tape,17,law.spec,mae,worst,len(fx),len(cx),groups,support)
        fresh,ms=timed(re_admit);raw,read_ms=timed(lambda:baseline(obs,fresh,qs));rs=json.loads(raw)['results']
        require(sum(z['result']['status']=='hypothesis'for z in rs)==expected,'strong current global re-admission')
        near=0
        for s,z in zip(samples,rs,strict=True):
            if z['result']['status']=='hypothesis':
                require(float(np.max(np.abs(np.asarray(z['result']['weights'])-s.states[3][17])))<1e-6,'strong fixed Spec held field')
                near+=1
        rows[-1]['strong_explicit_global_requal']=dict(hypotheses=near,ms=ms,read_ms=read_ms,fit=fresh.fit_count,cal=fresh.cal_count)
    step('initial',0,0)
    # Each source prefix packet is actual, independent new observation; no held target.
    for i in range(0,len(samples),8):mutate(tuple(op for s in samples[i:i+8]for op in prefix_ops(s)))
    require(law.digest==keep_digest and law.current()and global_law.current(),'prefix acquisition must not change initial law')
    step('postfit_prefix',16,16)
    # New actual validate chain outside explicit roster. Global TapeLaw is
    # correctly stale; explicit enrollment must preserve unrelated law.
    p=samples[0];z=mutate(target_ops(p,states={17:p.states[3][17]}))
    require(law.current()and not global_law.current()and law.digest==keep_digest,'explicit training enrollment preserves M plasticity independent of Theta')
    step('partial_validate_target_acquired',15,0,z,partial='observed_fact');strong_control(15)
    z=mutate(tuple(Revoke(_receipt(pin))for pin,r in o._active.values() if r.event==p.tag+'-event-2'))
    require(law.digest==keep_digest and law.current()and not global_law.current(),'source revoke not reenrollment')
    step('partial_target_revoked',15,0,z,partial='revoked_disputed_or_unknown_exception');strong_control(15)
    e=replace(extras[0],states=tuple({17:v[17]}for v in extras[0].states))
    z=mutate(tuple(full_fit(e)));require(law.current()and law.digest==keep_digest,'independent new fit source not implicitly enrolled')
    step('new_unenrolled_fit',15,0,z);strong_control(15)
    # Explicit enrollment of a genuine newly acquired, never-held source.
    members=tuple(sorted(law.members+(_id('lab',e.tag+'-event-2'),)));old=law
    law,metrics=law.refit(seed+17,members=members);require(law is not None and old.retired and law.serial==old.serial+1 and law.selection.fit_count==fit+1,'explicit actual enrollment refit')
    step('new_fit_explicit_enrollment',15,0,dict(new_fit_count=law.selection.fit_count))
    # Relevant real source pin-only change requires fresh explicit reissue.
    z=mutate(tuple(revision(w.fit[0],1,0,.2,restore=True)));require(not law.current(),'selected actual provenance revision must retire')
    step('selected_source_revision',0,0,z)
    old=law;law=old.requalify();require(old.retired and law.current(),'new exact same-Spec explicit admission')
    step('selected_explicit_requalify',15,0)
    def aba(s,relevant):
        # Actual source write+revoke same receipt. Compute its deterministic
        # receipt on separate authored source replica only, then one real CAS.
        k=0;pred=s.before_pred
        event=s.tag+'-event-'+str(k);group='temp-relevant'if relevant else'temp-unrelated'
        op=Write(paired(event,group,s.partition,s.ids[k],pred,s.ids[k+1],s.states[k],s.states[k+1],place=('lab',s.context,s.time-2+k)),None)
        rep=KnowledgeBody.loads(o.dumps());receipt=rep.write(op.packet,expected_prior=None).receipt;del rep
        before=g._state();r=mutate((op,Revoke(receipt)));require(before[1:]==g._state()[1:],'actual same-M ABA')
        return r
    old=law;z=aba(extras[1],False);require(law is old and law.current(),'unrelated ABA changed trained scope')
    step('unrelated_same_M_ABA',15,0,z)
    z=aba(w.fit[1],True);require(law.retired and not law.current(),'selected ABA must retire despite same final M')
    step('selected_same_M_ABA',0,0,z)
    old=law;law=old.requalify();require(law.current()and old.retired,'explicit new ABA requalification')
    step('selected_ABA_requalified',15,0)
    if hard:
        # Distinct actual prep predicate/event, same temporal need. The
        # final source fields/M are identical, but temporary ambiguity is
        # relevant to the selected source chronology.
        s=w.fit[2];pred='prep-'+str((int(s.before_pred.split('-')[1])+1)%4)
        ops=tuple(Write(paired('temporary-alternate-prep','alternate-'+z,s.partition,s.ids[0],pred,s.ids[1],s.states[0],s.states[1],place=('lab',s.context,s.time-2)),None)for z in ('red','blue'))
        replica=KnowledgeBody.loads(o.dumps());receipts=tuple(replica.write(x.packet,expected_prior=None).receipt for x in ops);del replica
        before=g._state();z=mutate(ops+tuple(Revoke(p)for p in receipts));require(before[1:]==g._state()[1:] and law.retired,'different-role temporal ABA must retire despite same final M')
        step('alternate_prep_chronology_ABA',0,0,z)
        old=law;law=old.requalify();require(old.retired and law.current(),'explicit chronology recovery')
        step('alternate_prep_explicit_requalify',15,0)

    # One direct bypass makes old pin stale; missing two sequential actual
    # transitions may never be consumed as a single qualified delta.
    obs.write(tuple(prefix_ops(extras[2])));previous=o._atlas._state;obs.write(tuple(prefix_ops(extras[3])))
    require(not law.current(),'unobserved current source transition')
    z=law.advance(previous,g.transition);require(law.retired,'missed transition fail closed')
    step('missed_transition',0,0,z)
    old=law;law=old.requalify();require(law.current()and old.retired,'explicit reconstruction from current selected receipts')
    step('missed_explicit_requalify',15,0)
    return dict(seed=seed,rep=rep,fit=fit,cal=cal,held=16,boot_ms=boot,initial_enrollment_ms=initial_ms,rows=rows)

def make(o,seed,rep):
    g=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation=rep,locality='direct'if rep=='flat'else'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19),100000000);return g,Observer(g)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep,strong='strong'in sys.argv[3:],hard='hard'in sys.argv[3:]);Path('enrollment_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
