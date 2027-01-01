"""Matched actual source acquisition experiments. Selection has no access to
new measurements, cal/guard values or held answers. Author creates new actual
facts only after immutable metadata eligibility and selection checks."""


def _purple_checked(condition, message=None):
    """Explicit detached source/benchmark invariant, also under python -O."""
    if not condition:
        if message is None: raise AssertionError()
        raise AssertionError(message())

import sys,json,gc
from dataclasses import dataclass,replace
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant,authored
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot,slots,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_plucker_plane_jan01.fixture import build_typed,matrix
from ..purple_hkb_plucker_plane_jan01.bench import init,typed_init,pure_family,measured,clean,incidence_held
from ..purple_hkb_plucker_plane_jan01.gate import Gate as PlaneGate
from ..purple_hkb_plucker_line_jan01.gate import Gate as LineGate
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS,TIGHT_EPS
from .planner import MODULE,fit_only,select,select_directional

def tag(seed,z):return f'w{seed}-active-incidence-fit-'+''.join(map(str,z))
def ids(seed,z):return tuple(f'{tag(seed,z)}-{j}'for j in range(4))
def prefix(seed):return f'w{seed}-independent-incidence-fit'
@dataclass(frozen=True,slots=True)
class Eligibility:
    owner:object
    tape_token:object
    guard_token:object
    pool:tuple
    digest:bytes

def issue_pool(b,g,pool):
    p=tuple(sorted(set(map(tuple,pool))));owner=b.gate.owner
    for z in p:
        _purple_checked((all((i in owner._anchors for i in ids(b.w.seed, z)))))
        _purple_checked((all((f'{tag(b.w.seed, z)}-event-{j}.{prefix(b.w.seed)}-{c}' not in owner._atlas._heads for j in range(3) for c in ('red', 'blue')))))
    return Eligibility(owner,g.tape.token,g.guard.token,p,sha256(bytes(n for z in p for n in z)).digest())
def validate_pool(b,g,e,picked,budget):
    _purple_checked((e.owner is b.gate.owner and e.tape_token is g.tape.token and (e.guard_token is g.guard.token)), lambda: ('stale or foreign eligibility'))
    _purple_checked((sha256(bytes((n for z in e.pool for n in z))).digest() == e.digest))
    _purple_checked((len(picked) == budget == len(set(map(tuple, picked))) and set(map(tuple, picked)) <= set(e.pool)), lambda: ('unregistered or duplicate coordinate'))

def reserved(seed,fa,fb,mode,axis,initial,lib):
    b=build_typed(seed,fa,fb,mode,axis,initial,lib if mode in ('exact_line','exact_plane')else None)
    used={s.cell for a in (b.fit,b.cal,b.guard_samples,b.held)for s in a};pool=[tuple(map(int,z))for z in ALL if slot(z)==0 and tuple(z)not in used]
    t=perf_counter();o=KnowledgeBody(f'incidence-target-{seed}',[i for s in b.fit+b.cal for i in s.ids]+[i for z in pool for i in ids(seed,z)],SCHEMA,deep_limit=4096)
    b.w.install(o,b.fit,(0,1,2),f'w{seed}-fit');b.w.install(o,b.cal,(0,1,2),f'w{seed}-cal');PersistentAtlas.attach(o);b.gate=TapeGate(o);b.build_ms=(perf_counter()-t)*1000
    return b,pool

def exact_author(w,s,lib,fa,mode,axis):
    # Match the independent W29 precise fixture author. This function is
    # called only after acquisition metadata is frozen; never imported by
    # planner. Labels are independently measured authored source data.
    m=MODULE[1 if mode=='exact_line'else 2];rng=np.random.default_rng(w.seed+92017)
    size=8 if mode=='exact_line'else 12;theta=np.r_[rng.normal(size=size)*.1,.31,-.42];anchors=(0,1)if size==8 else(0,1,2)
    c=m.Candidate(0,axis,anchors,theta.astype('<f8').tobytes(),1e-12);from ..purple_hkb_triple_route_jan01.routes import all_cells
    scale=max(1.,np.max(np.abs(m.predict(lib,c,all_cells(0))-.5))/.31);theta[:size]/=scale;c=m.Candidate(0,axis,anchors,theta.astype('<f8').tobytes(),1e-12)
    x=authored(w,s,variant(w,fa,'related'),'related','fit','active-incidence-fit');a=float(m.predict(lib,c,np.asarray([x.cell]))[0]);p=np.asarray(x.states[2][8]);q=dict(x.states[3]);q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    return replace(x,states=x.states[:3]+(q,))

def authored_new(b,z,fa,lib,mode,axis,conflict=False):
    a=Address(z,'fit',''.join(map(str,z)));s=author(b.w,a,DOMAINS[0],'structured')
    if mode in ('exact_line','exact_plane')and not conflict:x=exact_author(b.w,s,lib,fa,mode,axis)
    else:
        m=matrix(b.w,fa,z,'nonstationary'if conflict else mode,axis)
        x=authored(b.w,s,m,'related','fit','active-incidence-fit')
    _purple_checked((x.ids == ids(b.w.seed, z)));return x

def packet_list(b,s,revision=0,final=False):
    ops=[]
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        if final and j!=2:continue
        for c in ('red','blue'):
            if final and c!='red':continue
            p=paired(s.tag+'-event-'+str(j),prefix(b.w.seed)+'-'+c,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j),revision=revision)
            ops.append(Write(p,None if revision==0 else revision-1))
    return ops

def actual_acquire(b,g,pick,fa,lib,mode,axis,conflict=False):
    samples=[authored_new(b,tuple(z),fa,lib,mode,axis,conflict)for z in pick];ops=[op for s in samples for op in packet_list(b,s)];t=perf_counter();affected=[]
    for j in range(0,len(ops),60):
        a,_=g.transact('target',ops[j:j+60]);affected.extend(a)
    _purple_checked((not affected), lambda: ('unissued selected parent and unrelated issued domains must remain unchanged'))
    b.fit+=samples
    return samples,len(ops),(perf_counter()-t)*1000

def run_arm(seed,fa,fb,lib,mode,axis,initial,rank,budget,method,eps,conflict=False):
    b,pool=reserved(seed,fa,fb,mode,axis,initial,lib);cls=LineGate if rank==1 else PlaneGate;g,before,_=init(b,lib,eps,True,cls)
    if g._handle is not None or g.base.state.at(0)is not None:return dict(skipped='already issued',initial=before)
    pre=g.predictions(ALL[OWN!=0]);old=g.base.state.handles;td,_=g.tape.arrays(8);x,y=td['fit'];m=slots(x)==0;x,y=x[m],y[m];n0=len(x)
    e=issue_pool(b,g,pool);t=perf_counter();cand,fit=fit_only(lib,x,y,rank,eps);fitms=(perf_counter()-t)*1000
    plan=select_directional(lib,cand,x,y,e.pool,budget,rank,seed+1729)if method=='directional'else select(lib,cand,x,y,e.pool,budget,rank,method,seed+1729)
    out=dict(method=method,fit_proposal=fit,fit_proposal_ms=fitms,initial=before,plan=plan,model_heap_before=g.size(),target_build_ms=b.build_ms,guard_build_ms=b.guard_build_ms)
    if plan['state']!='proposed_evidence_not_issued':return out
    validate_pool(b,g,e,plan['picked'],budget);samples,ops,ms=actual_acquire(b,g,plan['picked'],fa,lib,mode,axis,conflict);td,_=g.tape.arrays(8);xx,yy=td['fit'];m=slots(xx)==0;xx,yy=xx[m],yy[m];_purple_checked((len(xx) == n0 + budget))
    actual_map={tuple(z):v for z,v in zip(xx,yy)};_purple_checked((all((actual_map[tuple(z)] == v for z, v in zip(x, y)))))
    predicted=MODULE[rank].predict(lib,cand,np.asarray(plan['picked']));observed=np.array([actual_map[tuple(z)]for z in plan['picked']]);
    # These are separately acquired actual facts. Proposal predictions are
    # recorded for diagnostics only, never training values.
    out.update(acquisition_receipts=ops,acquisition_ms=ms,actual_fit_count=len(xx),measured_alpha=observed.tolist(),hypothetical_alpha=predicted.tolist(),max_proposal_error=float(np.max(np.abs(observed-predicted))))
    try:validate_pool(b,g,e,plan['picked'],budget);raise AssertionError('stale pool accepted')
    except AssertionError as ex:_purple_checked((str(ex) == 'stale or foreign eligibility'))
    ar,diag=g.admit(eps,True);out['admission']=ar;out['model_heap_after']=g.size();np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre);_purple_checked((all((g.base.state.at(i) is h and h.current() for i, h in enumerate(old) if i != 0 and h is not None))))
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    out['actual']=measured(b,mem,q,g);out['diagnostic']=incidence_held(diag,mem,b.w,q,lib,g.tape,g.guard,MODULE[rank].predict)
    controls={}
    for a in ('typed','unrestricted'):
        cg,cr=typed_init(b,lib,a);controls[a]=dict(admission=cr,actual=measured(b,mem,q,cg));_purple_checked((controls[a]['actual']['outside'] == out['actual']['outside']));del cg
    out['controls']=controls;out['target_memory']=tape_memory(b.gate);out['guard_memory']=tape_memory(b.guard);out['target_check']=exact_tape(b.gate.tape,True)
    if g._handle is not None:
        h=g._handle;pv=g.predictions(ALL);s=samples[0];sid=s.tag+'-event-2.'+prefix(b.w.seed)+'-red';pin,row=b.gate.owner._active[sid]
        a,_=g.transact('target',[Revoke(_receipt(pin))]);_purple_checked((a == [0] and (not h.current())));_purple_checked((all((g.base.state.at(i) is v and v.current() for i, v in enumerate(old) if i != 0 and v is not None))))
        g.transact('target',packet_list(b,s,revision=row.revision+1,final=True));r,_=g.admit(eps,True);_purple_checked((r['accepted'] and (not h.current())));np.testing.assert_array_equal(g.predictions(ALL),pv)
        out['local_revoke']=dict(affected=a,old_stale=True,reissued=True,exact_all=True,actual=measured(b,mem,q,g))
    return out

def run(rep,mode,axis,initial,rank,budget,eps=FIT_EPS,conflict=False,directional=False):
    sa,sb=rep+1,rep+11;fa=pure_family(sa,axis)if mode=='geometry'else family(sa);fb=family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')];bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));out=dict(rep=rep,mode=mode,axis=axis,rank=rank,budget=budget,eps=eps,initial=initial,conflict=conflict,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),arms={})
    for method in (('directional','incidence','greedy','passive')if directional else('incidence','greedy','passive')):
        r=run_arm(rep+21,fa,fb,lib,mode,axis,initial,rank,budget,method,eps,conflict);out['arms'][method]=r
        print(json.dumps(clean(dict(rep=rep,method=method,progress=r.get('plan',{}).get('state'),issued=r.get('admission',{}).get('accepted'),global_bound=r.get('admission',{}).get('global_bound'),scope=r.get('actual',{}).get('scope'),proposal_error=r.get('max_proposal_error')))),file=sys.stderr,flush=True);gc.collect()
    return out
if __name__=='__main__':
    rep,mode,axis,initial,rank,budget,eps=sys.argv[1:8];r=run(int(rep),mode,int(axis),initial,int(rank),int(budget),float(eps),'conflict'in sys.argv,'directional'in sys.argv);print(json.dumps(clean(r),allow_nan=False),flush=True)
