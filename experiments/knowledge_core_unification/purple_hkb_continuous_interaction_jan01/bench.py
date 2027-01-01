"""Actual typed continuous interaction transfer, strong matched controls, source guard
support acquisition and local nonstationary drift lifecycle."""
import json,sys,gc,math
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,authored
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_triple_route_jan01.bench import measured
from ..purple_hkb_triple_route_jan01.read import predict
from .fixture import build_typed,matrix,reserve_ops
from .gate import Gate,decode
from ..purple_hkb_continuous_adapter_jan01.control import compare as whole_compare,held_diagnostic as whole_held
from ..purple_hkb_continuous_adapter_jan01.learned_control import compare as learned_compare,held_diagnostic
from .diagnostic import compare as pair_diag,held_diagnostic as pair_held
from .learned_pair import compare as learned_pair,held_diagnostic as learned_pair_held
from .model import axes_of
from .support_acquire import acquire as acquire_rank_support

def child(samples):return [z for z in samples if slot(z.cell)==0]
def source_ops(owner,w,samples,fa,axis,mode,prefix,rev):
    out=[]
    for s in child(samples):
        m=matrix(w,fa,s.cell,mode,axis,rev);new=authored(w,s,m,'random'if mode=='random'else'related')
        for grp in ('red','blue'):
            sid=s.tag+'-event-2.'+prefix+'-'+grp;old=owner._active[sid][1].revision
            p=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new.states[3],place=('lab',s.context,s.time),revision=old+1)
            out.append(Write(p,old))
    return out
def batches(g,which,ops):
    a=[]
    for j in range(0,len(ops),60):
        q,_=g.transact(which,ops[j:j+60]);a.extend(q)
    return a
def init(b,lib,arm,screen=True):
    g=Gate(b.gate,b.guard,lib);base=g.initialize();old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0])
    r=g.admit(arm,proof_screen=screen);np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(old)if i!=0 and h is not None)
    if g._handle is not None:assert g.size()<=4096 and g._handle.current() and np.isnan(g.leaf_values(g._handle,ALL[OWN!=0])).all()
    return g,dict(base=base,adapter=r,heap=g.size())
def unaffected(g,old,pre):
    assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(old)if i!=0 and h is not None)
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
def acquire_guard(b,g,mem,q,initial,screen=True):
    selected=initial.get('selected')
    if not b.reserve or not selected:return dict(skipped='no selected candidate or source reserve')
    f,axis,kind=selected
    axes=axes_of(axis)
    # Reserve shared metadata only; acquisition fills predeclared missing
    # selected phase×typed category, not target response outcomes.
    need=initial.get('guard',{}).get('guard_support',{}).get('missing_phase_joint',[])
    can=[s for s in b.reserve if tuple(s.cell[k]for k in (0,)+axes)in map(tuple,need)]
    if not can:return dict(skipped='reserve does not fill selected missing category',selected=selected,need=need)
    old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);s=can[0];ops=reserve_ops(b.w,s)
    assert not g._handle and not g.transact('guard',ops)[0]
    r=g.admit('interaction',proof_screen=screen);unaffected(g,old,pre);after=measured(b,mem,q,g)
    result=dict(acquired_receipts=len(ops),cell=s.cell,admission=r,after=after,exact_unaffected=True)
    if g._handle:
        h=g._handle;pv=g.predictions(ALL);sid=s.tag+'-event-2.'+f'w{b.w.seed}-interaction-guard-reserve-red'
        a,_=g.transact('guard',[Revoke(_receipt(b.guard.owner._active[sid][0]))]);assert a==[0]and not h.current()
        r0=g.admit('interaction',proof_screen=screen);assert not r0['accepted']and g._handle is None
        g.transact('guard',reserve_ops(b.w,s,1,True));r1=g.admit('interaction',proof_screen=screen);assert r1['accepted']and not h.current()
        np.testing.assert_array_equal(g.predictions(ALL),pv);unaffected(g,old,pre)
        result.update(revoke=r0,restore=r1,old_stale=True,actual=measured(b,mem,q,g))
    return result
def prior_lifecycle(g,source,prior,laws,index,screen=True):
    old=g.base.state.handles;h=g._handle;raw=g._record;before=g.predictions(ALL);selected=decode(raw)[0]
    deps=[r for r,z in enumerate(old)if z is not None and g.base.row(r)[3]==index]
    out=[r for r,z in enumerate(old)if z is not None and g.base.row(r)[3]!=index]
    sg=source.gate;s=source.fit[0];prefix=f'w{source.w.seed}-fit';event='interaction-prior-conflict-'+str(index)
    sg.transact([Write(paired(event,prefix+'-'+grp,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for grp in ('red','blue')])
    assert h.current()==(selected!=index)
    assert all(not old[i].current()for i in deps)and all(old[i].current()for i in out)
    affected=g.invalidate_sources();assert sorted(affected)==sorted(deps+([0]if selected==index else []))
    sg.transact([Revoke(_receipt(sg.owner._active[event+'.'+prefix+'-'+grp][0]))for grp in ('red','blue')]);assert not prior.current()
    new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);g.replace_prior(index,new)
    if deps:g.base.admit(sorted({i//2 for i in deps}),force_layout=True,only=deps)
    if selected==index:r=g.admit('interaction',proof_screen=screen);assert r['accepted'] and not h.current()
    else:r=None;assert g._handle is h and h.current() and g._record is raw
    assert all(g.base.state.at(i)is old[i]and old[i].current()for i in out)
    assert all(not old[i].current()and g.base.state.at(i)is not None for i in deps)
    np.testing.assert_array_equal(g.predictions(ALL),before)
    return dict(prior=index,adapter_dependent=selected==index,affected=affected,unaffected=out,adapter_exact_preserved=selected!=index,all_categorical_exact=True,reissue=r,source_check=exact_tape(sg.tape,True))

def lifecycle(b,g,fa,mem,q,mode,axis,priors=None,screen=True):
    old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);h=g._handle;before=g.predictions(ALL)
    ops=source_ops(b.gate.owner,b.w,b.fit,fa,axis,mode,f'w{b.w.seed}-fit',1)+source_ops(b.gate.owner,b.w,b.cal,fa,axis,mode,f'w{b.w.seed}-cal',1)
    a=batches(g,'target',ops);assert a==[0]and h is not None and not h.current()
    delayed=g.admit('interaction',proof_screen=screen);assert not delayed['accepted']and g._handle is None
    unaffected(g,old,pre)
    for s in child(b.held):assert predict(mem,request(s),8,g,HistoryIndex.issue(b.w.prefix)).weights is None
    guard_ops=source_ops(b.guard.owner,b.w,b.guard_samples,fa,axis,mode,f'w{b.w.seed}-guard-cal',1)
    batches(g,'guard',guard_ops);r=g.admit('interaction',proof_screen=screen);unaffected(g,old,pre)
    if not r['accepted']:return dict(target_ops=len(ops),guard_ops=len(guard_ops),delayed=delayed,admitted=r,refused=True,old_stale=True)
    for op in source_ops(b.w.truth,b.w,b.held,fa,axis,mode,f'w{b.w.seed}-held-truth',1):b.w.truth.write(op.packet,expected_prior=op.expected_prior)
    _,_,q2,_,_=law_facts(b.w,mem);after=measured(b,mem,q2,g);pv=g.predictions(ALL);old2=g._handle
    # Actual independent guard receipt loss, explicit revision reissue.
    s=child(b.guard_samples)[0];sid=s.tag+'-event-2.'+f'w{b.w.seed}-guard-cal-red';pin,row=b.guard.owner._active[sid]
    a,_=g.transact('guard',[Revoke(_receipt(pin))]);assert a==[0]and not old2.current()
    # Canonical old source payload with new revision via original actual
    # fixture state. Existing blue source remains revision1.
    m=matrix(b.w,fa,s.cell,mode,axis,1);new=authored(b.w,s,m,'related')
    p=paired(s.tag+'-event-2',f'w{b.w.seed}-guard-cal-red',s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new.states[3],place=('lab',s.context,s.time),revision=row.revision+1)
    g.transact('guard',[Write(p,row.revision)]);rr=g.admit('interaction',proof_screen=screen);assert rr['accepted']and not old2.current()
    np.testing.assert_array_equal(g.predictions(ALL),pv);unaffected(g,old,pre)
    source_lifecycle=[]
    if priors is not None:
        for source,prior,laws,index in priors:source_lifecycle.append(prior_lifecycle(g,source,prior,laws,index,screen))
        old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0])
    # Actual nonstationary local revision of target and guard; no stale
    # source prior fallback. User's known outside memory stays exact.
    old3=g._handle;random_ops=source_ops(b.gate.owner,b.w,b.fit,fa,axis,'nonstationary',f'w{b.w.seed}-fit',2)+source_ops(b.gate.owner,b.w,b.cal,fa,axis,'nonstationary',f'w{b.w.seed}-cal',2)
    a=batches(g,'target',random_ops);assert a==[0]and not old3.current()
    gr=source_ops(b.guard.owner,b.w,b.guard_samples,fa,axis,'nonstationary',f'w{b.w.seed}-guard-cal',2);batches(g,'guard',gr)
    refuse=g.admit('interaction',proof_screen=screen);assert not refuse['accepted']and g._handle is None;unaffected(g,old,pre)
    # Old held truth is intentionally not used to evaluate a new fact;
    # all affected parent predictions must refuse by current source gate.
    for s in child(b.held):assert predict(mem,request(s),8,g,HistoryIndex.issue(b.w.prefix)).weights is None
    return dict(target_ops=len(ops),guard_ops=len(guard_ops),delayed=delayed,admitted=r,after=after,restore=rr,restore_exact=True,old_stale=True,
                source_lifecycle=source_lifecycle,nonstationary_ops=len(random_ops)+len(gr),nonstationary_refusal=refuse,nonstationary_parent_refused=len(child(b.held)),unaffected=True,target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True))

def run(rep,mode='product',pair=(2,3),budget='standard',screen_compare=False,nonlinear=False,screen=True,rank_acquire=False):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')]
    bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));sa_m=source_summary(ba,pa,ra);sb_m=source_summary(bb,pb,rb)
    b=build_typed(rep+21,fa,fb,mode,pair,budget)
    g,r=init(b,lib,'interaction',screen);single,sr=init(b,lib,'single_axis',screen);add,ar=init(b,lib,'additive',screen);unlim,ur=init(b,lib,'unrestricted_pair',screen);ref=None
    if screen_compare:
        refg,ref=init(b,lib,'interaction',False);np.testing.assert_array_equal(g.predictions(ALL),refg.predictions(ALL));assert r['adapter'].get('selected')==ref['adapter'].get('selected')
    # All model selection and independent guard admission finished before
    # actual held truth is recovered; held labels never passed to learner.
    control,whole_specs=whole_compare(b.gate.tape,b.guard.tape,lib,rep);pd,pm=pair_diag(b.gate.tape,b.guard.tape,lib);lc,lm=learned_compare(b.gate.tape,b.guard.tape,lib,rep)if nonlinear else(None,None);lpc,lpm=learned_pair(b.gate.tape,b.guard.tape,lib,rep)if nonlinear else(None,None)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={k:measured(b,mem,q,v)for k,v in [('interaction',g),('single_axis',single),('additive',add),('unrestricted_pair',unlim)]}
    print(json.dumps(dict(progress=rep,mode=mode,interaction=r['adapter'].get('selected'),accepted=r['adapter']['accepted'],heap=r['heap'],actual={k:v['scope']for k,v in actual.items()})),file=sys.stderr,flush=True)
    res=dict(rep=rep,mode=mode,pair=pair,budget=budget,screen=screen,screen_compare=screen_compare,screen_reference=ref,counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[len(child(s))for s in (b.fit,b.cal,b.guard_samples)],
             support_plan=b.support_plan,learned_control=lm,learned_pair_control=lpm,learned_pair_held=learned_pair_held(lpc,mem,b.w,q,lib,b.gate.tape,b.guard.tape)if nonlinear else None,learned_held=held_diagnostic(lc,mem,b.w,q,lib,b.gate.tape,b.guard.tape)if nonlinear else None,interaction=r,single_axis=sr,additive=ar,unrestricted_pair=ur,pair_diagnostic=pm,pair_held_diagnostic=pair_held(pd,mem,b.w,q,lib,b.gate.tape,b.guard.tape),actual=actual,whole_controls=control,whole_held_diagnostic={k:whole_held(s,mem,b.w,q,b.gate.tape,b.guard.tape,lib)for k,s in whole_specs.items()},
             source_a=sa_m,source_b=sb_m,target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    if rank_acquire:res['rank_acquisition']=acquire_rank_support(b,g,fa,mem,q,screen)
    if mode=='guard_hole':res['guard_acquisition']=acquire_guard(b,g,mem,q,r['adapter'],screen)
    elif mode in ('product','additive','full','single_axis')and g._handle is not None:res['lifecycle']=lifecycle(b,g,fa,mem,q,mode,pair,[(bb[0],pb,lb,1),(ba[0],pa,la,0)]if screen_compare else None,screen)
    return res
def clean(x):
    if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v)for v in x]
    if isinstance(x,(float,np.floating)):return float(x)if math.isfinite(float(x))else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x
if __name__=='__main__':
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else'product';pair=tuple(map(int,sys.argv[3].split(',')))if len(sys.argv)>3 else(2,3);budget=sys.argv[4]if len(sys.argv)>4 else'standard'
    print(json.dumps(clean(run(rep,mode,pair,budget,'screen_compare'in sys.argv,'nonlinear'in sys.argv,'unscreened'not in sys.argv,'rank_acquire'in sys.argv)),allow_nan=False),flush=True)
