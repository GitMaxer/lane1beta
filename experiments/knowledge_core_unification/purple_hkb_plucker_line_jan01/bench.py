"""Actual fit-only global Plücker incidence, independent guard and strong
local-only/full/typed/unrestricted controls. Global uncertainty refusal
is distinct from diagnostic held accuracy."""
import sys,json,math,gc
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request,coordinates,same
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_deep_law_jan01.law import route,recover,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,authored
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_triple_route_jan01.bench import measured
from ..purple_hkb_triple_route_jan01.read import predict as actual_read
from ..purple_hkb_continuous_adapter_jan01.gate import Gate as TypedGate
from ..purple_hkb_continuous_adapter_jan01.learned_control import compare as learned_compare,held_diagnostic
from ..purple_hkb_continuous_adapter_jan01.control import compare as whole_compare,held_diagnostic as whole_held
from .fixture import build_typed,matrix
from .incidence import FIT_EPS,TIGHT_EPS,Candidate,predict
from ..purple_hkb_triple_route_jan01.routes import all_cells
from .gate import Gate
def pure_family(seed,axis):
    f=list(family(seed));m=f[axis].copy()
    for j in range(len(m)):
        if np.linalg.det(m[j])<0:m[j,:,1]*=-1
    f[axis]=m;return tuple(f)
def child(samples):return [z for z in samples if slot(z.cell)==0]
def init(b,lib,eps,dual=True):
    g=Gate(b.gate,b.guard,lib);base=g.initialize();old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);r,diag=g.admit(eps,dual)
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre);assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(old)if i!=0 and h is not None)
    if g._handle is not None:assert g.size()<=4096 and g._handle.current() and np.isnan(g.leaf_values(g._handle,ALL[OWN!=0])).all()
    return g,dict(base=base,adapter=r,heap=g.size()),diag
def typed_init(b,lib,arm):
    g=TypedGate(b.gate,b.guard,lib);base=g.initialize();r=g.admit(arm);return g,dict(base=base,adapter=r,heap=g.size())
def incidence_held(cand,mem,w,q,lib,tape,guard):
    if cand is None:return dict(near_exact=0,wrong=0,refused=len(child(w.held)))
    owner=mem.owner;assert mem.current()and mem.content_current();training=(tape,guard)+tuple(lib.source_tapes(cand.fam));out=dict(near_exact=0,wrong=0,refused=0)
    for j,s in enumerate(w.held):
        if slot(s.cell)!=0:continue
        req=request(s);a=route(owner,req.first);b=route(owner,req.second);rec=recover(mem,req.second)
        if a is None or b is None or not same(a.after,b.before)or rec is None or 8 not in rec[0]or any(set(a.groups+b.groups).intersection(t._groups)for t in training):out['refused']+=1;continue
        cell=coordinates(a.row,b.row,req.target,owner.roles);alpha=float(predict(lib,cand,np.asarray([cell]))[0])
        if not 0<=alpha<=1:out['refused']+=1;continue
        val=np.asarray(rec[0][8][1]);p=(1-alpha)*val+alpha*np.roll(val,1);out['near_exact'if np.max(np.abs(p-q[j]))<1e-6 else'wrong']+=1
    return out
def local_revoke(b,g,eps,mem,q,fa,axis,mode,dual=True):
    old=g._handle;pv=g.predictions(ALL);outside=g.base.state.handles;s=child(b.guard_samples)[0];sid=s.tag+'-event-2.'+f'w{b.w.seed}-guard-cal-red';pin,row=b.guard.owner._active[sid]
    a,_=g.transact('guard',[Revoke(_receipt(pin))]);assert a==[0]and not old.current()
    # Candidate must be independently reissued after actual guard revision.
    p=paired(s.tag+'-event-2',f'w{b.w.seed}-guard-cal-red',s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=row.revision+1)
    g.transact('guard',[Write(p,row.revision)]);r,_=g.admit(eps,dual)
    assert r['accepted']and not old.current();np.testing.assert_array_equal(g.predictions(ALL),pv)
    assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(outside)if i!=0 and h is not None)
    return dict(affected=a,admitted=r,old_stale=True,exact_all=True,actual=measured(b,mem,q,g))
def exact_drift(b,g,eps,mem,q,axis,dual):
    """Independently authored new precise line, actual local source
    revisions. Hidden coefficients stay in fixture author only."""
    lib=g.state.library;old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);h=g._handle
    rng=np.random.default_rng(b.w.seed+92018);theta=np.r_[rng.normal(size=8)*.1,.18,.73]
    true=Candidate(0,axis,(0,1),theta.astype('<f8').tobytes(),eps);scale=max(1.,np.max(np.abs(predict(lib,true,all_cells(0))-.5))/.31);theta[:8]/=scale
    true=Candidate(0,axis,(0,1),theta.astype('<f8').tobytes(),eps)
    def state(s):
        alpha=float(predict(lib,true,np.asarray([s.cell]))[0]);p=np.asarray(s.states[2][8]);z=dict(s.states[3]);z[8]=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)));return z
    def ops(owner,samples,prefix):
        out=[]
        for s in child(samples):
            z=state(s)
            for grp in ('red','blue'):
                sid=s.tag+'-event-2.'+prefix+'-'+grp;oldrev=owner._active[sid][1].revision
                p=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],z,place=('lab',s.context,s.time),revision=oldrev+1)
                out.append(Write(p,oldrev))
        return out
    def batches(which,ops):
        a=[]
        for j in range(0,len(ops),60):q,_=g.transact(which,ops[j:j+60]);a.extend(q)
        return a
    target=ops(b.gate.owner,b.fit,f'w{b.w.seed}-fit')+ops(b.gate.owner,b.cal,f'w{b.w.seed}-cal')
    assert batches('target',target)==[0]and not h.current()
    delayed,_=g.admit(eps,dual);assert not delayed['accepted']and g._handle is None
    for s in child(b.held):assert actual_read(mem,request(s),8,g,HistoryIndex.issue(b.w.prefix)).weights is None
    guard=ops(b.guard.owner,b.guard_samples,f'w{b.w.seed}-guard-cal');batches('guard',guard);r,_=g.admit(eps,dual)
    assert all(g.base.state.at(i)is v and v.current()for i,v in enumerate(old)if i!=0 and v is not None);np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    for op in ops(b.w.truth,b.w.held,f'w{b.w.seed}-held-truth'):b.w.truth.write(op.packet,expected_prior=op.expected_prior)
    _,_,q2,_,_=law_facts(b.w,mem);after=measured(b,mem,q2,g)
    res=dict(target_ops=len(target),guard_ops=len(guard),delayed=delayed,admitted=r,actual=after,old_stale=not h.current(),outside_exact=True)
    if g._handle is not None:
        h2=g._handle;pv=g.predictions(ALL);s=child(b.guard_samples)[0];sid=s.tag+'-event-2.'+f'w{b.w.seed}-guard-cal-red';pin,row=b.guard.owner._active[sid]
        a,_=g.transact('guard',[Revoke(_receipt(pin))]);assert a==[0]and not h2.current()
        p=paired(s.tag+'-event-2',f'w{b.w.seed}-guard-cal-red',s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],state(s),place=('lab',s.context,s.time),revision=row.revision+1)
        g.transact('guard',[Write(p,row.revision)]);r2,_=g.admit(eps,dual);assert r2['accepted']and not h2.current();np.testing.assert_array_equal(g.predictions(ALL),pv)
        res.update(restore=r2,restore_exact=True,actual_restored=measured(b,mem,q2,g))
    return res

def run(rep,mode='arbitrary',axis=2,budget='sparse',nonlinear=True,dual=True,line_drift=False):
    sa,sb=rep+1,rep+11;fa=pure_family(sa,axis)if mode=='geometry'else family(sa);fb=family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')]
    bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));sa_m=source_summary(ba,pa,ra);sb_m=source_summary(bb,pb,rb)
    b=build_typed(rep+21,fa,fb,mode,axis,budget,lib if mode=='exact_line'else None);g,r,diag=init(b,lib,FIT_EPS,dual);tight,tr,td=init(b,lib,TIGHT_EPS,dual)
    typed,ty=typed_init(b,lib,'typed');unlim,ur=typed_init(b,lib,'unrestricted');exact=None;er=None;ed=None
    if mode=='exact_line':exact,er,ed=init(b,lib,1e-12,dual)
    # Nonlinear comparison and full models same actual source observations,
    # no held labels given either optimizer.
    lc,lm=learned_compare(b.gate.tape,b.guard.tape,lib,rep)if nonlinear else(None,None)
    whole,accepted=whole_compare(b.gate.tape,b.guard.tape,lib,rep)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={k:measured(b,mem,q,v)for k,v in [('global',g),('tight',tight),('typed',typed),('unrestricted',unlim)]+([('exact',exact)]if exact is not None else[])}
    dh=incidence_held(diag,mem,b.w,q,lib,b.gate.tape,b.guard.tape);th=incidence_held(td,mem,b.w,q,lib,b.gate.tape,b.guard.tape)
    print(json.dumps(dict(progress=rep,mode=mode,global_accepted=r['adapter']['accepted'],tight_accepted=tr['adapter']['accepted'],diag=dh,typed=actual['typed']['scope'],global_actual=actual['global']['scope'])),file=sys.stderr,flush=True)
    res=dict(rep=rep,mode=mode,axis=axis,budget=budget,dual_bound=dual,counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[len(child(s))for s in (b.fit,b.cal,b.guard_samples)],
             global_line=r,tight_line=tr,exact_line=er,exact_diagnostic=incidence_held(ed,mem,b.w,q,lib,b.gate.tape,b.guard.tape)if exact is not None else None,typed=ty,unrestricted=ur,actual=actual,incidence_diagnostic=dh,tight_diagnostic=th,learned_control=lm,
             learned_held=held_diagnostic(lc,mem,b.w,q,lib,b.gate.tape,b.guard.tape)if nonlinear else None,whole_controls=whole,
             whole_held_diagnostic={k:whole_held(s,mem,b.w,q,b.gate.tape,b.guard.tape,lib)for k,s in accepted.items()},
             source_a=sa_m,source_b=sb_m,target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    # Only genuine global-bound capability may be exercised as issued
    # law, not any locally accurate diagnostic candidate.
    if line_drift and exact is not None and exact._handle is not None:res['exact_drift']=exact_drift(b,exact,1e-12,mem,q,axis,dual)
    elif g._handle is not None:res['local_revoke']=local_revoke(b,g,FIT_EPS,mem,q,fa,axis,mode,dual)
    elif tight._handle is not None:res['local_revoke']=local_revoke(b,tight,TIGHT_EPS,mem,q,fa,axis,mode,dual)
    elif exact is not None and exact._handle is not None:res['local_revoke']=local_revoke(b,exact,1e-12,mem,q,fa,axis,mode,dual)
    return res
def clean(x):
    if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v)for v in x]
    if isinstance(x,(float,np.floating)):return float(x)if math.isfinite(float(x))else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x
if __name__=='__main__':
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else'arbitrary';axis=int(sys.argv[3])if len(sys.argv)>3 else 2;budget=sys.argv[4]if len(sys.argv)>4 else'sparse'
    print(json.dumps(clean(run(rep,mode,axis,budget,'no_nonlinear'not in sys.argv,'reference_bound'not in sys.argv,'line_drift'in sys.argv)),allow_nan=False),flush=True)
