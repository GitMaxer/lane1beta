"""Matched strict-issued fast vs full-rehash local bank, same actual source
measurements and independent complete reconstruction costs in both arms."""
import sys,json,copy,resource
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.body import _receipt
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_fast_tape_jan01.gate import Revoke
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_issued_fast_read_jan01.authority import Issuer
from ..purple_hkb_issued_fast_read_jan01.library import make
from ..purple_hkb_issued_fast_read_jan01.bench import wrap,tape_memory,source_summary_metered
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_plucker_plane_jan01.bench import measured,clean
from ..purple_hkb_triple_route_jan01.read import predict as actual_read
from ..purple_hkb_direct_pair_compression_jan01.fixture import build
from ..purple_hkb_direct_pair_compression_jan01.model import cat
from ..purple_hkb_local_pair_bank_jan01.gate import Gate as SlowGate
from ..purple_hkb_local_pair_bank_jan01.model import decode
from ..purple_hkb_local_pair_bank_jan01.bench import source_ops,hold_truth,handles,outside_and_siblings
from .gate import Gate,Snapshot,ClassicGate

def audit_slow(g):return dict(inventory=Gate._inventory(g),model=Gate._model(g,g._raw))
def timed(fn):t=perf_counter();r=fn();return r,(perf_counter()-t)*1000

def scope_read(b,mem,q,g):
    hist=HistoryIndex.issue(b.w.prefix);r=dict(near_exact=0,refused=0,wrong=0);t=perf_counter()
    for j,s in enumerate(b.w.held):
        if slot(s.cell)!=0:continue
        z=actual_read(mem,request(s),8,g,hist);assert not z.execution_permitted
        if z.status=='hypothesis':assert z.level is None and len(z.source_pins)==4;r['near_exact'if np.max(abs(np.asarray(z.weights)-q[j]))<1e-6 else'wrong']+=1
        else:assert z.weights is None;r['refused']+=1
    return r,(perf_counter()-t)*1000

def performance(bc,bf,mc,mf,qc,qf,c,f,axis):
    for k in range(16):
        s=decode(c._raw)
        if s.active_at(k):assert c.row(16+k)==f.row(16+k)
    cells=ALL[OWN==0];sample=cells[::8];scalar={};grid={};scope={};whole={}
    for rep in range(3):
        order=(('classic',c,bc,mc,qc),('fast',f,bf,mf,qf))if rep%2==0 else(('fast',f,bf,mf,qf),('classic',c,bc,mc,qc))
        for k,g,b,m,q in order:
            vals,ms=timed(lambda:np.asarray([g.alpha(z)for z in sample]));scalar.setdefault(k,[]).append(ms)
            if k=='classic':vc=vals
            else:vf=vals
            vals,ms=timed(lambda:g.predictions(ALL));grid.setdefault(k,[]).append(ms)
            if k=='classic':gc=vals
            else:gf=vals
            sc,ms=scope_read(b,m,q,g);scope.setdefault(k,[]).append(ms)
            if k=='classic':sr_c=sc
            else:sr_f=sc
        np.testing.assert_array_equal(vc,vf);np.testing.assert_array_equal(gc,gf);assert sr_c==sr_f
    # Whole actual HKB path includes identical outside gate workload.
    rc=measured(bc,mc,qc,c);rf=measured(bf,mf,qf,f);assert rc['scope']==rf['scope']and rc['outside']==rf['outside']
    return dict(scalar=scalar,grid=grid,scope=scope,whole=dict(classic=rc,fast=rf),scope_counts=sr_c,ratios={k:median(v['classic'])/median(v['fast'])for k,v in [('scalar',scalar),('grid',grid),('actual_scope',scope)]},whole_ratio=rc['read_ms']/rf['read_ms'])

def actual_stage(b,g,fa,pair,axis,k,mode,which,fast):
    if which=='target':a,_=source_ops(b,b.gate.owner,b.fit,fa,pair,axis,k,mode,f'w{b.w.seed}-fit');d,_=source_ops(b,b.gate.owner,b.cal,fa,pair,axis,k,mode,f'w{b.w.seed}-cal');ops=a+d
    else:ops,_=source_ops(b,b.guard.owner,b.guard_samples,fa,pair,axis,k,mode,f'w{b.w.seed}-guard-cal')
    t=perf_counter();a,touch,r=g.transact(which,ops);update_ms=(perf_counter()-t)*1000;assert not a and touch==[k]
    if fast:audit=r['independent_audits'];am=sum(v['inventory']['wall_ms']+v['model']['wall_ms']for v in audit);total=update_ms
    else:
        audit,am=timed(lambda:audit_slow(g));total=update_ms+am
    return dict(receipts=len(ops),wall_ms=update_ms,audit_ms=am,equal_audit_total_ms=total,audit=audit)

def init_bank(b,g,fast):
    base,base_ms=timed(g.initialize);r,ms=timed(g.admit_initial);require=r['accepted'];assert require,r
    if fast:audit=r['independent_audits'];am=sum(v['inventory']['wall_ms']+v['model']['wall_ms']for v in audit);total=ms
    else:audit,am=timed(lambda:audit_slow(g));total=ms+am
    return dict(base=base,base_ms=base_ms,initial=r,wall_ms=ms,audit_ms=am,equal_audit_total_ms=total,audit=audit,heap=g.size())

def run(rep,pair=(2,3)):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_wrap=[wrap(b)for b in ba+bb];lib,lib_ms=timed(lambda:make((pa,pb)))
    bc=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);bf=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);target_wrap=[wrap(bc),wrap(bf)];c=ClassicGate(bc.gate,bc.guard,lib);f=Gate(bf.gate,bf.guard,lib);cr=init_bank(bc,c,False);fr=init_bank(bf,f,True)
    assert c._raw==f._raw and c.size()<=4096 and f.size()<=4096;axis=decode(f._raw).axis
    print(json.dumps(clean(dict(rep=rep,initial=True,classic_heap=c.size(),fast_heap=f.size(),classic_admit_ms=cr['wall_ms'],fast_admit_ms=fr['wall_ms'],fast_audit_ms=fr['audit_ms']))),file=sys.stderr,flush=True)
    mc=HybridMemory.acquire(bc.w.prefix,tuple(SCHEMA),width=512,seed=bc.w.seed);mf=HybridMemory.acquire(bf.w.prefix,tuple(SCHEMA),width=512,seed=bf.w.seed);_,_,qc,_,_=law_facts(bc.w,mc);_,_,qf,_,_=law_facts(bf.w,mf);np.testing.assert_array_equal(qc,qf)
    initial=performance(bc,bf,mc,mf,qc,qf,c,f,axis);snap=f.snapshot();old=handles(f,axis);oldraw=f._raw;assert all(snap.current(k)for k in range(16));external=dict(snapshot=heap(snap,{id(f),id(f._token)}),old_handles=heap(tuple(old.values()),{id(f),id(f._token)}))
    # External re-seal/adoption and equal-content root replacement negatives.
    try:f._publish(bytes(bytearray(oldraw)));raise AssertionError('external fast publication accepted')
    except ValueError:pass
    assert f._raw is oldraw
    try:copy.copy(f);raise AssertionError('fast gate copy accepted')
    except TypeError:pass
    roots=f.tape.roots;f.tape.roots=tuple(list(roots));assert f.tape.roots is not roots and not f.current()and not old[0].current()and not snap.current(0);f.tape.roots=roots;assert all(h.current()for h in old.values())
    cell=next(iter(f.tape._cells));value=f.tape._cells[cell]
    try:f.tape._cells[cell]=value;raise AssertionError('unauthorized guarded map write accepted')
    except ValueError:pass
    assert f.current()
    # Actual source duplicate-revoke rollback; no local proof/cache mutation.
    x=next(v for v in bf.fit if slot(v.cell)==0);pin,row=bf.gate.owner._active[x.tag+'-event-2.'+f'w{bf.w.seed}-fit-red'];tt=f.tape.token
    try:f.transact('target',[Revoke(_receipt(pin)),Revoke(_receipt(pin))]);raise AssertionError('duplicate transaction accepted')
    except (ValueError,KeyError):pass
    assert f._raw is oldraw and f.tape.token is tt and all(h.current()for h in old.values())
    stages=[]
    for k,mode in ((0,'scalar'),(1,'escape')):
        pre=c.predictions(ALL);np.testing.assert_array_equal(pre,f.predictions(ALL));co=handles(c,axis);fo=handles(f,axis)
        ct=actual_stage(bc,c,fa,pair,axis,k,mode,'target',False);ft=actual_stage(bf,f,fa,pair,axis,k,mode,'target',True);assert c._raw==f._raw;outside_and_siblings(c,axis,k,pre,co);outside_and_siblings(f,axis,k,pre,fo);assert not snap.current(k)
        lagc=c.admit(k);lagf=f.admit(k);assert not lagc['accepted']and not lagf['accepted']
        cg=actual_stage(bc,c,fa,pair,axis,k,mode,'guard',False);fg=actual_stage(bf,f,fa,pair,axis,k,mode,'guard',True);assert c._raw==f._raw
        ca,cm=timed(lambda:c.admit(k));audit,am=timed(lambda:audit_slow(c));fa0,fm=timed(lambda:f.admit(k));assert ca['accepted']==fa0['accepted']and c._raw==f._raw
        outside_and_siblings(c,axis,k,pre,co);outside_and_siblings(f,axis,k,pre,fo);assert not snap.current(k)
        hn=hold_truth(bc,fa,pair,axis,k,mode);assert hold_truth(bf,fa,pair,axis,k,mode)==hn;_,_,qc,_,_=law_facts(bc.w,mc);_,_,qf,_,_=law_facts(bf.w,mf);np.testing.assert_array_equal(qc,qf)
        perf=performance(bc,bf,mc,mf,qc,qf,c,f,axis);stages.append(dict(category=k,mode=mode,target_classic=ct,target_fast=ft,guard_classic=cg,guard_fast=fg,lag_classic=lagc,lag_fast=lagf,admit_classic=ca,admit_fast=fa0,admit_classic_ms=cm,admit_classic_audit_ms=am,admit_classic_equal_audit_total_ms=cm+am,admit_fast_ms=fm,classic_audit=audit,performance=perf,held_truth_ops=hn,old_snapshot_current=[j for j in range(16)if snap.current(j)],new_snapshot_current=[j for j in range(16)if f.snapshot().current(j)],exact_all=True))
        print(json.dumps(clean(dict(rep=rep,category=k,ratios=perf['ratios'],whole_ratio=perf['whole_ratio'],classic_heap=c.size(),fast_heap=f.size(),fast_target_audit_ms=ft['audit_ms']))),file=sys.stderr,flush=True)
    return dict(rep=rep,pair=pair,source_a=source_summary_metered(ba,pa,ra),source_b=source_summary_metered(bb,pb,rb),source_wrap=source_wrap,library_ms=lib_ms,target_wrap=target_wrap,classic_initial=cr,fast_initial=fr,initial_performance=initial,external=external,negative=dict(external_publish_refused=True,root_clone_refused=True,guarded_map_refused=True,rollback_exact=True),stages=stages,final_audit=f.audit_full(),classic_model=c.size(),fast_model=f.size(),target_classic=tape_memory(bc.gate),target_fast=tape_memory(bf.gate),guard_classic=tape_memory(bc.guard),guard_fast=tape_memory(bf.guard),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]),tuple(map(int,sys.argv[2]))if len(sys.argv)>2 else(2,3))),allow_nan=False),flush=True)
