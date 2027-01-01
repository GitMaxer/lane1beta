"""Matched exact full Stamp reuse reference vs lightweight generation-ticket reuse.
All active category finite-output proofs independently replay at publication;
actual changed source Stamp must fully reconstruct. No external audit reuse.
"""
import sys,json,resource,gc,copy,weakref
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from .library import make
from .meter import wrap,tape_memory,source_summary_metered
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_plucker_plane_jan01.bench import clean
from ..purple_hkb_direct_pair_compression_jan01.fixture import build
from ..purple_hkb_local_pair_bank_jan01.bench import source_ops,hold_truth,handles,outside_and_siblings
from ..purple_hkb_local_pair_bank_jan01.model import decode
from .stamp_gate import Gate as CompleteGate
from ..purple_hkb_local_pair_issued_fast_jan01.bench import timed,performance
from .gate import Gate

def init_bank(b,g,reuse):
    boot,bm=timed(g.bootstrap_audit)if reuse else(None,0.);rr,ms0=timed(g.initialize);r,ms=timed(g.admit_initial);return dict(bootstrap=boot,bootstrap_ms=bm,base=rr,base_ms=ms0,admitted=r,admit_ms=ms,heap=g.size())
def stage(b,g,fa,pair,axis,k,mode,which):
    if which=='target':a,_=source_ops(b,b.gate.owner,b.fit,fa,pair,axis,k,mode,f'w{b.w.seed}-fit');d,_=source_ops(b,b.gate.owner,b.cal,fa,pair,axis,k,mode,f'w{b.w.seed}-cal');ops=a+d
    else:ops,_=source_ops(b,b.guard.owner,b.guard_samples,fa,pair,axis,k,mode,f'w{b.w.seed}-guard-cal')
    t=perf_counter();a,touch,r=g.transact(which,ops);ms=(perf_counter()-t)*1000;assert not a and touch==[k];return dict(receipts=len(ops),wall_ms=ms,audits=r['independent_audits'],pending_not_readable=r.get('pending_not_readable'))

def prior_cycle(c,r,axis,owner,prior,laws,index):
    # Same actual source Issuer shared by both model controls. Independently
    # reissued source library state per arm; audit counts not inferred from
    # externally specified source index, derive changed Stamp identities.
    oldc=handles(c,axis);oldr=handles(r,axis);pre=c.predictions(ALL);np.testing.assert_array_equal(pre,r.predictions(ALL));selected=decode(r._raw).fam;dependent=selected==index
    co=c.base.state.handles;ro=r.base.state.handles;deps=[j for j,h in enumerate(co)if h is not None and c.base.row(j)[3]==index];other=[j for j,h in enumerate(co)if h is not None and j not in deps]
    sg=owner.gate;s=owner.fit[0];prefix=f'w{owner.w.seed}-fit';event='reuse-source-prior-conflict-'+str(index)
    sg.transact([Write(paired(event,prefix+'-'+k,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for k in ('red','blue')]);assert all(not h.current()for h in oldr.values()if h is not None)
    ac,cm=timed(c.invalidate_sources);(ar,al),rm=timed(lambda:r.invalidate_sources(True));assert al[0]['inventory']['reconstructed']==[2+3*index];assert ac==ar and (ar[1]==list(range(16))if dependent else not ar[1]);
    if not dependent:assert all(h.current()for h in oldr.values()if h is not None)
    sg.transact([Revoke(_receipt(sg.owner._active[event+'.'+prefix+'-'+k][0]))for k in ('red','blue')]);assert not prior.current();new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);_,cpm=timed(lambda:c.replace_prior(index,new));pl,rpm=timed(lambda:r.replace_prior(index,new,True));assert pl[0]['inventory']['reconstructed']==[2+3*index];_,cbm=timed(lambda:c.rebind_outside(deps));bl,rbm=timed(lambda:r.rebind_outside(deps,True));assert not bl[0]['inventory']['reconstructed']
    cnew=rnew=None
    if dependent:
        cnew,ca=timed(c.admit_initial);rnew,ra=timed(r.admit_initial);assert cnew['accepted']and rnew['accepted'];assert all(not h.current()for h in oldr.values()if h is not None)
    else:assert all(h.current()for h in oldr.values()if h is not None)
    assert all(c.base.state.at(j)is co[j]and co[j].current() and r.base.state.at(j)is ro[j]and ro[j].current()for j in other);np.testing.assert_array_equal(c.predictions(ALL),pre);np.testing.assert_array_equal(r.predictions(ALL),pre)
    return dict(prior=index,dependent=dependent,affected=ar,exact_all=True,old_category_current=not dependent,complete_invalidate_ms=cm,reuse_invalidate_ms=rm,complete_replace_ms=cpm,reuse_replace_ms=rpm,complete_outside_ms=cbm,reuse_outside_ms=rbm,complete_reissue=cnew,reuse_reissue=rnew,reuse_invalidate_audits=al,reuse_replace_audits=pl,reuse_outside_audits=bl)

def run(rep,pair=(2,3),conflict=True):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);source_wrap=[wrap(b)for b in ba+bb];lib=make((pa,pb))
    bc=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);br=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);tw=[wrap(bc),wrap(br)];c=CompleteGate(bc.gate,bc.guard,lib);r=Gate(br.gate,br.guard,lib);ci=init_bank(bc,c,True);ri=init_bank(br,r,True);out=dict(rep=rep,pair=pair,source_a=source_summary_metered(ba,pa,ra),source_b=source_summary_metered(bb,pb,rb),source_wrap=source_wrap,target_wrap=tw,complete_initial=ci,reuse_initial=ri,stages=[])
    if not ci['admitted']['accepted']or not ri['admitted']['accepted']:return out
    assert c._raw==r._raw;axis=decode(r._raw).axis;mc=HybridMemory.acquire(bc.w.prefix,tuple(SCHEMA),width=512,seed=bc.w.seed);mr=HybridMemory.acquire(br.w.prefix,tuple(SCHEMA),width=512,seed=br.w.seed);_,_,qc,_,_=law_facts(bc.w,mc);_,_,qr,_,_=law_facts(br.w,mr);np.testing.assert_array_equal(qc,qr)
    out["ticket_negative"]={}
    ticket=br.gate.ticket();stamp=br.gate.tape.token
    assert type(ticket)is object and not gc.get_referents(ticket) and copy.copy(ticket)is not ticket
    assert br.guard.ticket()is not ticket
    # Exact current Stamp identity remains mandatory, even if a clone carries the same lightweight ticket.
    br.gate.tape.token=copy.copy(stamp);assert br.gate.tape.token is not stamp and not br.gate.current()
    try:br.gate.ticket();raise AssertionError("cloned source Stamp authorized ticket")
    except ValueError:pass
    br.gate.tape.token=stamp;assert br.gate.current()and br.gate.ticket()is ticket
    # A foreign ticket cannot be substituted in a current Stamp. Simulate immutable-field corruption only for this check.
    object.__setattr__(stamp,"ticket",br.guard.ticket());assert not br.gate.current()
    object.__setattr__(stamp,"ticket",ticket);assert br.gate.current()
    # Real duplicate revoke rollback must leave exact current ticket/Stamp.
    sample=br.fit[0];sid=sample.tag+"-event-2."+f"w{br.w.seed}-fit-red";pin=br.gate.owner._active[sid][0]
    try:br.gate.transact([Revoke(_receipt(pin)),Revoke(_receipt(pin))]);raise AssertionError("partial duplicate revoke unexpectedly committed")
    except (ValueError,KeyError):pass
    assert br.gate.current()and br.gate.ticket()is ticket and br.gate.tape.token is stamp
    raw=r._raw;h=next(v for v in handles(r,axis).values()if v is not None);same=bytes(bytearray(raw));assert same==raw and same is not raw
    r._raw=same;r._issued=same;assert not r.current()and not h.current()
    r._raw=raw;r._issued=raw;assert r.current()and h.current()
    try:r._audit_issued=tuple(list(r._audit_stamps));raise AssertionError("external audit-issued slot writable")
    except AttributeError:pass
    assert not hasattr(r,"_run")
    out["ticket_negative"]=dict(bare=True,foreign=True,clone=True,rollback=True,paired_model_reseal=True,private_audit_issuance=True,bytes=sys.getsizeof(ticket))
    del stamp
    out['initial_perf']=performance(bc,br,mc,mr,qc,qr,c,r,axis)
    print(json.dumps(clean(dict(rep=rep,initial=True,complete=ci['heap'],reuse=ri['heap'],boot_ms=ri['bootstrap_ms'],first_reused=ri['admitted']['independent_audits'][0]['inventory']['reused']))),file=sys.stderr,flush=True)
    if conflict:out['dependent_prior']=prior_cycle(c,r,axis,ba[0],pa,la,0)
    for k,mode in ((0,'scalar'),(1,'escape')):
        pre=c.predictions(ALL);np.testing.assert_array_equal(pre,r.predictions(ALL));co=handles(c,axis);ro=handles(r,axis);old=r._audit_stamps
        ct=stage(bc,c,fa,pair,axis,k,mode,'target');old_stamp=weakref.ref(br.gate.tape.token);rt=stage(br,r,fa,pair,axis,k,mode,'target');assert old_stamp()is None and rt['pending_not_readable'];assert rt['audits'][0]['inventory']['reconstructed']==[0]and len(rt['audits'][0]['inventory']['reused'])==7;assert r._audit_stamps[0]is not old[0]and all(r._audit_stamps[j]is old[j]for j in range(1,8));assert all(not gc.get_referents(t)for t in old);assert rt['audits'][0]['inventory']['old_ticket_extra']==sys.getsizeof(object());outside_and_siblings(c,axis,k,pre,co);outside_and_siblings(r,axis,k,pre,ro);assert c._raw==r._raw
        lc=c.admit(k);lr=r.admit(k);assert not lc['accepted']and not lr['accepted'];old=r._audit_stamps;cg=stage(bc,c,fa,pair,axis,k,mode,'guard');old_stamp=weakref.ref(br.guard.tape.token);rg=stage(br,r,fa,pair,axis,k,mode,'guard');assert old_stamp()is None and rg['pending_not_readable'];assert rg['audits'][0]['inventory']['reconstructed']==[1]and all(r._audit_stamps[j]is old[j]for j in range(8)if j!=1);assert rg['audits'][0]['inventory']['old_ticket_extra']==sys.getsizeof(object());assert c._raw==r._raw
        ca,cm=timed(lambda:c.admit(k));ra0,rm=timed(lambda:r.admit(k));assert ra0['accepted']and ca['accepted']and c._raw==r._raw;(audit,)=ra0['independent_audits'];assert not audit['inventory']['reconstructed']and len(audit['inventory']['reused'])==8 and audit['model']['active']==16
        outside_and_siblings(c,axis,k,pre,co);outside_and_siblings(r,axis,k,pre,ro);hn=hold_truth(bc,fa,pair,axis,k,mode);assert hold_truth(br,fa,pair,axis,k,mode)==hn;_,_,qc,_,_=law_facts(bc.w,mc);_,_,qr,_,_=law_facts(br.w,mr);np.testing.assert_array_equal(qc,qr);perf=performance(bc,br,mc,mr,qc,qr,c,r,axis)
        out['stages'].append(dict(category=k,mode=mode,target_complete=ct,target_reuse=rt,guard_complete=cg,guard_reuse=rg,lag_complete=lc,lag_reuse=lr,admit_complete=ca,admit_reuse=ra0,admit_complete_ms=cm,admit_reuse_ms=rm,performance=perf,exact_all=True,old_target_and_guard_stamp_collected=True));print(json.dumps(clean(dict(rep=rep,category=k,target_ratio=ct['wall_ms']/rt['wall_ms'],guard_ratio=cg['wall_ms']/rg['wall_ms'],admit_ratio=cm/rm,recomputed=rt['audits'][0]['inventory']['reconstructed'],complete_heap=c.size(),reuse_heap=r.size()))),file=sys.stderr,flush=True)
    if conflict:out['unrelated_prior']=prior_cycle(c,r,axis,bb[0],pb,lb,1)
    out['final_audit']=r.audit_full();assert len(out['final_audit']['inventory']['reconstructed'])==8;out['complete_heap']=c.size();out['reuse_heap']=r.size();out['seal_heap']=heap(r._audit_stamps,{id(s)for s in r._audit_stamps});out['target_complete_memory']=tape_memory(bc.gate);out['target_reuse_memory']=tape_memory(br.gate);out['guard_complete_memory']=tape_memory(bc.guard);out['guard_reuse_memory']=tape_memory(br.guard);out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Equal-content external audit tuple replacement is not an issuer proof.
    old=r._audit_stamps;raw=r._raw;h=next(v for v in handles(r,axis).values()if v is not None);r._audit_stamps=tuple(list(old));assert r._audit_stamps is not old and not h.current()
    try:r.audit_full();raise AssertionError('external resealed audit tuple adopted')
    except ValueError:pass
    assert not r.current()and r._raw is None and r._audit_stamps is None and not h.current();out['external_reseal_blocked']=True
    return out
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]),tuple(map(int,sys.argv[2]))if len(sys.argv)>2 else(2,3),'no_conflict'not in sys.argv)),allow_nan=False),flush=True)
