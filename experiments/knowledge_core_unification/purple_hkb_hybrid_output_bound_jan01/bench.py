"""Actual HKB independent source fits; matched incidence/pseudoinverse/LP
hybrid and direct unrestricted controls with frozen source noise thresholds."""
import sys,json,gc
from time import perf_counter
import numpy as np
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_plucker_plane_jan01.fixture import build_typed
from ..purple_hkb_plucker_plane_jan01.bench import init,typed_init,pure_family,measured,clean,local_revoke,incidence_held
from ..purple_hkb_plucker_plane_jan01.gate import Gate as OldPlane
from ..purple_hkb_plucker_line_jan01.gate import Gate as OldLine
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from ..purple_hkb_active_incidence_jan01.bench import reserved,actual_acquire,issue_pool,validate_pool
from .gate import Gate,PlaneGate,DirectGate,decode
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_transfer_prior_jan01.prior import issue
from ..purple_hkb_fast_tape_jan01.law import rebind
from .proof import MODULE,unrestricted_predict

def prior_lifecycle(g,source,prior,laws,index,eps,lp):
    old=g.base.state.handles;h=g._handle;raw=g._record;before=g.predictions(ALL);selected=decode(raw)[1]
    deps=[r for r,z in enumerate(old)if z is not None and g.base.row(r)[3]==index];out=[r for r,z in enumerate(old)if z is not None and g.base.row(r)[3]!=index]
    sg=source.gate;s=source.fit[0];prefix=f'w{source.w.seed}-fit';event='hybrid-output-prior-conflict-'+str(index)
    sg.transact([Write(paired(event,prefix+'-'+grp,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for grp in ('red','blue')]);assert h.current()==(selected!=index)
    assert all(not old[i].current()for i in deps)and all(old[i].current()for i in out);affected=g.invalidate_sources();assert sorted(affected)==sorted(deps+([0]if selected==index else []))
    sg.transact([Revoke(_receipt(sg.owner._active[event+'.'+prefix+'-'+grp][0]))for grp in ('red','blue')]);assert not prior.current();new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);g.replace_prior(index,new)
    if deps:g.base.admit(sorted({i//2 for i in deps}),force_layout=True,only=deps)
    if selected==index:r,_=g.admit(eps,lp);assert r['accepted']and not h.current()
    else:r=None;assert g._handle is h and h.current()and g._record is raw
    assert all(g.base.state.at(i)is old[i]and old[i].current()for i in out);assert all(not old[i].current()and g.base.state.at(i)is not None for i in deps);np.testing.assert_array_equal(g.predictions(ALL),before)
    return dict(prior=index,adapter_dependent=selected==index,affected=affected,unaffected=out,adapter_exact_preserved=selected!=index,all_categorical_exact=True,reissue=r,source_check=exact_tape(sg.tape,True))

def run(rep,mode,axis,initial,rank,eps=FIT_EPS,acquisition=None,lifecycle=False,stress=False):
    sa,sb=rep+1,rep+11;fa=pure_family(sa,axis)if mode=='geometry'else family(sa);fb=family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')];bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));oldcls=OldLine if rank==1 else OldPlane;cls=Gate if rank==1 else PlaneGate
    if stress:
        from .stress import find
        b,pool=reserved(rep+21,fa,fb,mode,axis,initial,lib);seed_gate=oldcls(b.gate,b.guard,lib);seed_gate.initialize();pick,plan=find(lib,0,axis,pool,eps,rep+1129,8)
        if pick is None:return dict(rep=rep,mode=mode,axis=axis,rank=rank,eps=eps,stress=plan,source_mutations=0)
        # All original parent fit rows removed through actual receipt revokes.
        # No label/outcome consulted by metadata search. Independent cal/guard
        # and outside source histories unchanged.
        drop=[s for s in b.fit if slot(s.cell)==0];ops=[]
        for s in drop:
            pin,row=b.gate.owner._active[s.tag+'-event-2.'+f'w{b.w.seed}-fit-red'];ops.append(Revoke(_receipt(pin)))
        a,_=seed_gate.transact('target',ops);assert all(i==0 for i in a);b.fit=[s for s in b.fit if slot(s.cell)!=0]
        e=issue_pool(b,seed_gate,pool);validate_pool(b,seed_gate,e,pick,len(pick));s,n,ms=actual_acquire(b,seed_gate,pick,fa,lib,mode,axis);acq=dict(receipts=n,prior_red_revokes=len(ops),wall_ms=ms,cells=pick,stress=plan)
    elif acquisition is None:b=build_typed(rep+21,fa,fb,mode,axis,initial,lib if mode in ('exact_line','exact_plane')else None);acq=None
    else:
        b,pool=reserved(rep+21,fa,fb,mode,axis,initial,lib);seed_gate=oldcls(b.gate,b.guard,lib);seed_gate.initialize();e=issue_pool(b,seed_gate,pool);validate_pool(b,seed_gate,e,acquisition,len(acquisition));s,ops,ms=actual_acquire(b,seed_gate,acquisition,fa,lib,mode,axis);acq=dict(receipts=ops,wall_ms=ms,cells=acquisition)
    base,br,bd=init(b,lib,eps,True,oldcls);pinv,pr,pd=init(b,lib,eps,False,cls);lp,lr,ld=init(b,lib,eps,True,cls);direct0,dr0,dd0=init(b,lib,eps,False,DirectGate);direct,dr,dd=init(b,lib,eps,True,DirectGate)
    typed,ty=typed_init(b,lib,'typed');unlim,ur=typed_init(b,lib,'unrestricted')
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    arms={'incidence':(base,br,bd),'hybrid_pinv':(pinv,pr,pd),'hybrid_lp':(lp,lr,ld),'direct_pinv':(direct0,dr0,dd0),'direct_lp':(direct,dr,dd),'typed':(typed,ty,None),'unrestricted':(unlim,ur,None)};actual={};diag={}
    for key,(g,r,c)in arms.items():
        actual[key]=measured(b,mem,q,g)
        if key not in ('typed','unrestricted'):diag[key]=incidence_held(c,mem,b.w,q,lib,b.gate.tape,b.guard.tape,unrestricted_predict if key.startswith('direct')else MODULE[rank].predict)
    out=dict(rep=rep,mode=mode,axis=axis,rank=rank,eps=eps,initial=initial,acquisition=acq,counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[sum(slot(s.cell)==0 for s in a)for a in(b.fit,b.cal,b.guard_samples)],arms={k:v[1]for k,v in arms.items()},actual=actual,diagnostic=diag,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    print(json.dumps(clean(dict(rep=rep,progress={k:v['scope']for k,v in actual.items()},bounds={k:r[1]['adapter'].get('global_bound')for k,r in arms.items()}))),file=sys.stderr,flush=True)
    # Exercise new capability local guard lifecycle only after all arms have
    # been measured. Shared source wrappers from other arms deliberately go
    # stale; do not use after mutation.
    for key,g,dual in [('hybrid_lp',lp,True),('hybrid_pinv',pinv,False),('direct_lp',direct,True),('direct_pinv',direct0,False)]:
        if g._handle is not None:
            out['local_revoke']=dict(arm=key,result=local_revoke(b,g,eps,mem,q,fa,axis,mode,dual))
            if lifecycle:out['prior_lifecycle']=[prior_lifecycle(g,source,prior,laws,i,eps,dual)for source,prior,laws,i in ((bb[0],pb,lb,1),(ba[0],pa,la,0))]
            break
    return out
if __name__=='__main__':
    rep,mode,axis,initial,rank,eps=sys.argv[1:7];acq=None
    if len(sys.argv)>7 and sys.argv[7]not in ('lifecycle','stress'):
        f,arm=sys.argv[7:9];acq=json.load(open(f))['arms'][arm]['plan']['picked']
    print(json.dumps(clean(run(int(rep),mode,int(axis),initial,int(rank),float(eps),acq,'lifecycle'in sys.argv,'stress'in sys.argv)),allow_nan=False),flush=True)
