"""Actual category-local source acquisition/revision under one compact shared
core, delayed independent guard, bounded raw escapes and full-refit control.
"""
import sys,json
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build,variant,alpha
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_plucker_plane_jan01.bench import init,measured,clean
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from ..purple_hkb_direct_pair_compression_jan01.fixture import build,matrix as truth_matrix
from ..purple_hkb_direct_pair_compression_jan01.model import cat
from ..purple_hkb_direct_pair_compression_jan01.gate import Gate as WholeGate
from ..purple_hkb_continuous_interaction_jan01.fixture import rot,hashval
from .gate import Gate
from .model import decode,categorized

def matrix(w,fa,cell,pair,mode):
    if mode=='restore':return truth_matrix(w,fa,cell,'arbitrary_pair',pair,0)
    if mode=='escape':return truth_matrix(w,fa,cell,'rank2',pair,0)
    if mode=='nonstationary':return truth_matrix(w,fa,cell,'nonstationary',pair,0)
    assert mode=='scalar';k,j=pair;old=.1+.8*hashval((w.seed,k,j,cell[k],cell[j],'interaction-arbitrary',0));a=.88 if old<.5 else .12
    m=list(variant(w,fa,'related'));r0=np.array(m[1],copy=True);base=r0[cell[1]];r0[cell[1]]=(1-a)*base+a*(rot(.79)@base);m[1]=r0;return tuple(m)

def source_ops(b,owner,samples,fa,pair,axis,k,mode,prefix):
    ops=[];saved=[]
    for s in samples:
        if slot(s.cell)!=0 or int(cat(np.asarray([s.cell]),axis)[0])!=k:continue
        a=alpha(b.w,s.cell,matrix(b.w,fa,s.cell,pair,mode),'related');p=np.asarray(s.states[2][8]);new=dict(s.states[3]);new[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
        for grp in ('red','blue'):
            sid=s.tag+'-event-2.'+prefix+'-'+grp;pin,row=owner._active[sid];revision=row.revision+1;packet=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=revision);ops.append(Write(packet,row.revision));saved.append((s,grp,new,prefix))
    return ops,saved

def stage_actual(g,b,fa,pair,axis,k,mode,which):
    if which=='target':
        o1,s1=source_ops(b,b.gate.owner,b.fit,fa,pair,axis,k,mode,f'w{b.w.seed}-fit');o2,s2=source_ops(b,b.gate.owner,b.cal,fa,pair,axis,k,mode,f'w{b.w.seed}-cal');ops=o1+o2;saved=s1+s2
    else:ops,saved=source_ops(b,b.guard.owner,b.guard_samples,fa,pair,axis,k,mode,f'w{b.w.seed}-guard-cal')
    affected=[];touch=[];t=perf_counter()
    for j in range(0,len(ops),60):a,v,_=g.transact(which,ops[j:j+60]);affected.extend(a);touch.extend(v)
    assert not affected and sorted(set(touch))==[k],(which,affected,touch,k)
    return len(ops),saved,(perf_counter()-t)*1000

def hold_truth(b,fa,pair,axis,k,mode):
    ops,_=source_ops(b,b.w.truth,b.w.held,fa,pair,axis,k,mode,f'w{b.w.seed}-held-truth')
    for o in ops:b.w.truth.write(o.packet,expected_prior=o.expected_prior)
    return len(ops)

def handles(g,axis):
    c=ALL[OWN==0];return {k:g.locate(c[cat(c,axis)==k][0])for k in range(16)}
def outside_and_siblings(g,axis,k,pre,old):
    c=ALL[OWN==0];mask=(OWN!=0)|(cat(ALL,axis)!=k);np.testing.assert_array_equal(g.predictions(ALL[mask]),pre[mask])
    for j,h in old.items():
        if h is not None and j!=k:assert h.current()
    if old[k]is not None:assert not old[k].current()

def revoke_guard(g,b,saved,axis,k):
    s,grp,new,prefix=next(a for a in saved if a[1]=='red');owner=b.guard.owner;sid=s.tag+'-event-2.'+prefix+'-'+grp;pin,row=owner._active[sid];old=handles(g,axis);pre=g.predictions(ALL);a,t,_=g.transact('guard',[Revoke(_receipt(pin))]);assert not a and t==[k];outside_and_siblings(g,axis,k,pre,old);r=g.admit(k);assert not r['accepted']
    packet=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=row.revision+1);a,t,_=g.transact('guard',[Write(packet,row.revision)]);assert not a and t==[k];rr=g.admit(k);assert rr['accepted']and not old[k].current();np.testing.assert_array_equal(g.predictions(ALL),pre);outside_and_siblings(g,axis,k,pre,old);return dict(refusal=r,reissued=rr,old_stale=True,exact_all=True)

def prior_cycle(g,axis,source,prior,laws,index):
    s=decode(g._raw);dependent=s.fam==index;old=handles(g,axis);outside=g.base.state.handles;pre=g.predictions(ALL);raw=g._raw
    deps=[i for i,h in enumerate(outside)if h is not None and g.base.row(i)[3]==index];other=[i for i,h in enumerate(outside)if h is not None and g.base.row(i)[3]!=index]
    sg=source.gate;x=source.fit[0];prefix=f'w{source.w.seed}-fit';event='local-pair-prior-conflict-'+str(index)
    sg.transact([Write(paired(event,prefix+'-'+k,'fit',x.ids[2],x.target_pred,x.ids[3],x.states[2],x.states[3],place=('lab',x.context,x.time)),None)for k in ('red','blue')]);assert all(h.current()==(not dependent)for h in old.values()if h is not None)
    a,t=g.invalidate_sources();assert sorted(a)==sorted(deps)and sorted(t)==(list(range(16))if dependent else[])
    sg.transact([Revoke(_receipt(sg.owner._active[event+'.'+prefix+'-'+k][0]))for k in ('red','blue')]);assert not prior.current();new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);g.replace_prior(index,new);g.rebind_outside(deps)
    if dependent:r=g.admit_initial(s.eps,s.lp);assert r['accepted']and all(not h.current()for h in old.values()if h is not None)
    else:r=None;assert g._raw is raw and all(h.current()for h in old.values()if h is not None)
    assert all(g.base.state.at(i)is outside[i]and outside[i].current()for i in other);np.testing.assert_array_equal(g.predictions(ALL),pre);return dict(prior=index,dependent=dependent,affected=t,base_affected=a,exact_all=True,old_category_current=not dependent,reissue=r)

def run(rep,pair=(2,3),max_escapes=8,whole_every=True,source_cycle=False):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));b=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);g=Gate(b.gate,b.guard,lib);base=g.initialize();r=g.admit_initial(FIT_EPS,True)
    out=dict(rep=rep,pair=pair,base=base,initial=r,allocation=b.allocation,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),stages=[])
    if not r['accepted']:return out
    s=decode(g._raw);axis=s.axis;assert s.rank==1 and s.n()==16 and axis==(pair[0]|pair[1]<<3)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem);out['initial_actual']=measured(b,mem,q,g);first=handles(g,axis);orig=g.predictions(ALL);out['caller_held_handles_heap']=heap(tuple(first.values()),{id(g),id(g._token)});out['initial_numeric_bytes']=s.numeric();out['initial_record_bytes']=len(g._raw)
    print(json.dumps(clean(dict(rep=rep,initial=True,heap=g.size(),numeric=s.numeric(),record=len(g._raw),external_handles=out['caller_held_handles_heap'],scope=out['initial_actual']['scope']))),file=sys.stderr,flush=True)
    # Exact same-source rollback attempt: valid first revoke then invalid
    # duplicate revoke in one batch; parent model and source token unchanged.
    s0=next(v for v in b.fit if slot(v.cell)==0);pin,row=b.gate.owner._active[s0.tag+'-event-2.'+f'w{b.w.seed}-fit-red'];raw=g._raw;stamp=g._stamp;tt=g.tape.token
    try:g.transact('target',[Revoke(_receipt(pin)),Revoke(_receipt(pin))]);raise AssertionError('duplicate transaction unexpectedly accepted')
    except (ValueError,KeyError):pass
    assert g._raw is raw and g._stamp is stamp and g.tape.token is tt and all(h.current()for h in first.values());out['rollback_exact']=True
    if source_cycle:
        out['prior_cycle']=[prior_cycle(g,axis,v,p,l,i)for v,p,l,i in ((bb[0],pb,lb,1),(ba[0],pa,la,0))];first=handles(g,axis)
    cap_failed=None;stages=[(0,'scalar')]+[(k,'escape')for k in range(1,max_escapes+1)]+[(15,'nonstationary')]
    for j,(k,mode)in enumerate(stages):
        pre=g.predictions(ALL);old=handles(g,axis);target,_,tm=stage_actual(g,b,fa,pair,axis,k,mode,'target');outside_and_siblings(g,axis,k,pre,old);lag=g.admit(k);assert not lag['accepted'],'guard lag unexpectedly accepted';outside_and_siblings(g,axis,k,pre,old)
        gn,saved,gm=stage_actual(g,b,fa,pair,axis,k,mode,'guard');r=g.admit(k);outside_and_siblings(g,axis,k,pre,old);hn=hold_truth(b,fa,pair,axis,k,mode);_,_,q,_,_=law_facts(b.w,mem);actual=measured(b,mem,q,g);s=decode(g._raw);record=dict(category=k,mode=mode,target_ops=target,guard_ops=gn,held_truth_ops=hn,target_ms=tm,guard_ms=gm,lag=lag,admitted=r,actual=actual,heap=g.size(),numeric_bytes=s.numeric(),record_bytes=len(g._raw),active=s.active.bit_count(),escapes=len(s.patches),all_unaffected_exact=True)
        if j==0 and r['accepted']:record['guard_aba']=revoke_guard(g,b,saved,axis,k)
        if mode=='escape'and not r['accepted']and 'cap' in r['reason']and cap_failed is None:cap_failed=k
        if whole_every:
            t=perf_counter();whole,wr,wd=init(b,lib,FIT_EPS,True,WholeGate);wv=whole.predictions(ALL);mask=(OWN==0)&(cat(ALL,axis)!=k)&np.isfinite(pre);record['whole_refit']=dict(adapter=wr['adapter'],heap=wr['heap'],wall_ms=(perf_counter()-t)*1000,actual=measured(b,mem,q,whole),old_unaffected_exact=int(np.count_nonzero(wv[mask]==pre[mask])),old_unaffected_count=int(mask.sum()));del whole
        out['stages'].append(record);print(json.dumps(clean(dict(rep=rep,category=k,mode=mode,accepted=r['accepted'],route=r.get('mode'),reason=r.get('reason'),active=s.active.bit_count(),escape=len(s.patches),heap=g.size(),actual=actual['scope']))),file=sys.stderr,flush=True)
    if cap_failed is not None:
        # Free one actual escape by restoring original true scalar law, then
        # explicitly reissue a previously cap-refused category. No automatic
        # revival; the original issued category handle remains stale.
        s=decode(g._raw);k=next(iter(s.patches));pre=g.predictions(ALL);old=handles(g,axis);target,_,tm=stage_actual(g,b,fa,pair,axis,k,'restore','target');outside_and_siblings(g,axis,k,pre,old);lag=g.admit(k);assert not lag['accepted'];gn,_,gm=stage_actual(g,b,fa,pair,axis,k,'restore','guard');r=g.admit(k);outside_and_siblings(g,axis,k,pre,old);hn=hold_truth(b,fa,pair,axis,k,'restore');_,_,q,_,_=law_facts(b.w,mem);assert not first[cap_failed].current();assert handles(g,axis)[cap_failed]is None;rr=g.admit(cap_failed);assert not first[cap_failed].current();out['reclaim']=dict(category=k,previously_refused=cap_failed,target_ops=target,guard_ops=gn,held_truth_ops=hn,restored=r,explicit_reissue=rr,no_auto_revival=True,actual=measured(b,mem,q,g),heap=g.size(),active=decode(g._raw).active.bit_count())
    out['target_check']=exact_tape(g.tape,True);out['guard_check']=exact_tape(g.guard,True);out['target_memory']=tape_memory(b.gate);out['guard_memory']=tape_memory(b.guard);return out
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]),tuple(map(int,sys.argv[2]))if len(sys.argv)>2 else(2,3),int(sys.argv[3])if len(sys.argv)>3 else 8,'no_whole'not in sys.argv,'source_cycle'in sys.argv)),allow_nan=False),flush=True)
