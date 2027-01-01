"""Actual source lifecycle: exact prospective shared operator vs ordinary
independent local fit; whole consolidation only bit-identical.
"""
import json,sys,gc
from hashlib import sha256
from statistics import median
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_switch_transfer_jan01.bench import packets
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_triple_route_jan01.fixture import build_triple
from ..purple_hkb_triple_route_jan01.routes import HIDDEN,WHOLE,side,descriptor,mask_for,all_cells
from ..purple_hkb_triple_route_jan01.bench import measured,exact_off_domain
from ..purple_hkb_triple_route_jan01.read import predict
from .gate import Gate,intern_stats,unpack,whole_map,whole_raw,heap
from .extended_gate import Gate as ExtendedGate
from ..purple_hkb_triple_route_jan01.gate import State as PlainState,pack as plain_pack

def child(samples,route,v):return [z for z in samples if slot(z.cell)==0 and side(z.cell,route)==v]
def independent_gate(b,lib,mixed=False,extended=False):
    g=(ExtendedGate if extended else Gate)(b.gate,b.guard,lib);r=g.admit(allow_split=False,fit_mode='strict');old=g.state.handles;pre=g.predictions(ALL[OWN!=0])
    if not mixed:q=g.admit([0],fit_mode='scope')
    else:
        # Compose mixed proof classes BEFORE any leaf is issued; do not
        # downgrade an existing scope capability or retune held outputs.
        props,layouts,metrics=g.plan([0],fit_mode='strict')
        for leaf,(fam,blob,m)in list(props.items()):
            if leaf[2]==0:
                x,p=g.independent_fit(fam,*leaf,'scope')
                if x is None:del props[leaf]
                else:props[leaf]=(fam,x,p)
        td,_=g.tape.arrays(8);gd,_=g.guard.arrays(8);gx,gy=gd['validate']
        require(len(gx)>=128 and not len(gd['fit'][0])and not {tuple(x)for p in ('fit','validate')for x in td[p][0]}&{tuple(x)for x in gx},'independent guard floor/overlap')
        project,_=g._construct(g.state,props,[0],layouts,None)
        require(g.size(project)<=BYTE_CAP,'mixed target-only projected cap')
        new,gm=g._construct(g.state,props,[0],layouts,(gx,gy))
        require(g.size(new)<=BYTE_CAP,'mixed initial model cap');g._publish(new)
        q=dict(active=[h.idx for h in new.active_handles],preselected={str(k):v[0]for k,v in props.items()},guard=gm)
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    assert all(g.state.at(i)is h and h.current()for i,h in enumerate(old)if i>=2 and h is not None)
    return g,r,q
def switch_matrix(w,fb,mode):
    m=variant(w,fb,'related')
    if mode=='incompatible':
        y=list(m);a=np.array(y[1],copy=True);theta=.71;rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        a[0]=rot@a[0];y[1]=a;m=tuple(y)
    return m
def footprint(g):
    s=g.state;skip={id(g),id(g.actual),id(g.independent)}|{id(t)for t in s.library.tapes}
    plain=PlainState(s.library,plain_pack(unpack(s.table,s.layout)),s.layout,s.active_handles,s.proof_modes,s.target_token,s.guard_token)
    return dict(model_heap=g.size(),state_heap=heap(s,set(skip)),plain_equivalent_state_heap=heap(plain,set(skip)),whole_proof_bytes=len(whole_raw(s)),**intern_stats(s))
def timing(g):
    x=all_cells(0);ref=g.predictions(x);a=[];b=[];c=[];d=[];e=[]
    cells=x[::16]
    for _ in range(5):
        t=perf_counter();y=g.predictions(x);a.append((perf_counter()-t)*1000);np.testing.assert_array_equal(y,ref)
        t=perf_counter();local=np.full(len(x),np.nan)
        for v in (0,1):
            z=g.leaf_values(g.state.at(v),x);m=np.isfinite(z);local[m]=z[m]
        c.append((perf_counter()-t)*1000);np.testing.assert_array_equal(local,ref)
        t=perf_counter();scalar=np.array([g.alpha(z)for z in cells]);d.append((perf_counter()-t)*1000);np.testing.assert_array_equal(scalar,ref[::16])
        if g.whole_current(0):
            t=perf_counter();z=g.whole_values(0,x);b.append((perf_counter()-t)*1000);np.testing.assert_array_equal(z,ref)
            t=perf_counter();w=np.array([g.whole_alpha(z)for z in cells]);e.append((perf_counter()-t)*1000);np.testing.assert_array_equal(w,scalar)
    return dict(all_active_grid_ms=median(a),parent_only_leaf_grid_ms=median(c),whole_grid_ms=median(b)if b else None,
                local16_scalar_ms=median(d),whole16_scalar_ms=median(e)if e else None)
def source_conflict(g,b,source,prior,laws,mem,q,route,share):
    old=g.state.handles;before=g.predictions(ALL);whole_before=g.whole_current(0);source_t=source.gate;s=source.fit[0];prefix=f'w{source.w.seed}-fit';event='exact-coarsen-source-conflict'
    dep=[r[0]*2+r[2]for r in unpack(g.state.table,g.state.layout)if r[3]==1];out=[r[0]*2+r[2]for r in unpack(g.state.table,g.state.layout)if r[3]==0]
    assert 0 in dep and 1 in dep
    source_t.transact([Write(paired(event,prefix+'-'+grp,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for grp in ('red','blue')])
    assert all(not old[i].current()for i in dep) and all(old[i].current()for i in out)
    assert not g.whole_current(0)and np.isnan(g.whole_values(0,all_cells(0))).all()
    affected=g.invalidate_sources();assert affected==dep
    source_t.transact([Revoke(_receipt(source_t.owner._active[event+'.'+prefix+'-'+grp][0]))for grp in ('red','blue')]);assert not prior.current()
    newprior=issue(prior.base,prior.axis,[rebind(l)for l in laws]);g.replace_prior(1,newprior)
    if share:
        other=[i for i in dep if i!=0];g.admit(sorted({i//2 for i in other}),force_layout=True,only=other);r=g.shared_admit(0);assert r['accepted']
    else:r=g.admit(sorted({i//2 for i in dep}),force_layout=True,only=dep)
    assert all(g.state.at(i)is old[i]and old[i].current()for i in out)
    assert all(not old[i].current()and g.state.at(i)is not None for i in dep)
    np.testing.assert_array_equal(g.predictions(ALL),before)
    c=g.coarsen(0)
    if whole_before:assert c['accepted'] and g.whole_current(0)
    return dict(affected=affected,unaffected=out,whole_before=whole_before,whole_after=c['accepted'],restored_exact=True,old_stale=True,reissue=r,coarsen=c,
                actual=measured(b,mem,q,g),source_check=exact_tape(source_t.tape,True))

def unrelated_source_conflict(g,source,prior,laws):
    old=g.state.handles;before=g.predictions(ALL);whole=whole_raw(g.state);current=g.whole_current(0);sg=source.gate;s=source.fit[0];prefix=f'w{source.w.seed}-fit';event='exact-coarsen-unrelated-A-conflict'
    dep=[r[0]*2+r[2]for r in unpack(g.state.table,g.state.layout)if r[3]==0];out=[r[0]*2+r[2]for r in unpack(g.state.table,g.state.layout)if r[3]==1]
    require(0 in out and 1 in out and bool(dep),'unrelated A family required')
    sg.transact([Write(paired(event,prefix+'-'+grp,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for grp in ('red','blue')])
    assert all(not old[i].current()for i in dep) and all(old[i].current()for i in out)
    assert g.whole_current(0)==current and whole_raw(g.state)==whole
    a=g.invalidate_sources();assert a==dep and whole_raw(g.state)==whole
    sg.transact([Revoke(_receipt(sg.owner._active[event+'.'+prefix+'-'+grp][0]))for grp in ('red','blue')]);assert not prior.current()
    new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);g.replace_prior(0,new);g.admit(sorted({i//2 for i in dep}),force_layout=True,only=dep)
    assert all(g.state.at(i)is old[i]and old[i].current()for i in out)
    assert all(not old[i].current()and g.state.at(i)is not None for i in dep)
    np.testing.assert_array_equal(g.predictions(ALL),before);assert g.whole_current(0)==current and whole_raw(g.state)==whole
    if current:np.testing.assert_array_equal(g.whole_values(0,all_cells(0)),before[OWN==0])
    return dict(affected=a,unaffected=out,whole_current=current,whole_proof_exact=True,all_categorical_exact=True,source_check=exact_tape(sg.tape,True))

def run_arm(seed,fa,fb,lib,hidden,mode,arm,source=None,prior=None,laws=None,mixed=False,extended=False,other_source=None,other_prior=None,other_laws=None):
    b=build_triple(seed,fa,fb,hidden,'structured',True);g,r,init=independent_gate(b,lib,mixed,extended)
    if descriptor(g.layout(0))!=descriptor(hidden)or any(g.state.at(j)is None for j in (0,1)):
        return dict(skipped='initial route or guard not qualified',route=g.layout(0),active=init['active'],selected=init['preselected'])
    route=g.layout(0);old=g.state.handles;assert g.row(0)[3]==0 and g.row(1)[3]==1
    mode_before={str(h.idx):g.proof_mode(h)for h in g.state.active_handles}
    if mixed:assert mode_before['0']=='scope' and mode_before['1']=='strict'
    original=g.predictions(ALL);outside=~mask_for(ALL,0,route,0);base_heap=g.size();base_stats=intern_stats(g.state)
    initial_coarsen=g.coarsen(0);assert not initial_coarsen['accepted'] and initial_coarsen['reason']=='different source prior'
    assert not g.shared_admit(0)['accepted']  # active leaf cannot be changed by sharing
    mb=switch_matrix(b.w,fb,mode);ops=packets(b.w,child(b.fit,route,0),0,mb,'related',f'w{seed}-fit',1)+packets(b.w,child(b.cal,route,0),0,mb,'related',f'w{seed}-cal',1)
    affected=[]
    for j in range(0,len(ops),60):
        a,_=g.transact('target',ops[j:j+60]);affected.extend(a)
    assert affected==[0]and not old[0].current()and old[1].current()
    before_delay=g.state
    if arm=='shared':delay=g.shared_admit(0);assert not delay['accepted']and g.state is before_delay
    else:delay=g.admit([0],force_layout=True,only=[0]);assert g.state.at(0)is None
    np.testing.assert_array_equal(g.predictions(ALL[outside]),original[outside])
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=seed)
    for s in child(b.held,route,0):assert predict(mem,request(s),8,g,HistoryIndex.issue(b.w.prefix)).weights is None
    guard_ops=packets(b.w,child(b.guard_samples,route,0),0,mb,'related',f'w{seed}-guard-cal',1)
    for j in range(0,len(guard_ops),60):g.transact('guard',guard_ops[j:j+60])
    if arm=='shared':
        before_share=g.state;ad=g.shared_admit(0);shared=ad['accepted']
        if not shared:
            assert g.state is before_share and g.state.at(0)is None
            # Explicit alternative control, not hidden fallback of shared API.
            alternative=g.admit([0],force_layout=True,only=[0])
        else:alternative=None
    else:ad=g.admit([0],force_layout=True,only=[0]);shared=False;alternative=None
    assert g.state.at(0)is not None and g.row(0)[3]==g.row(1)[3]==1 and g.state.at(1)is old[1]and old[1].current()
    assert not old[0].current()
    np.testing.assert_array_equal(g.predictions(ALL[outside]),original[outside])
    if mode=='incompatible'and arm=='shared':assert not shared
    for op in packets(b.w,child(b.held,route,0),0,mb,'related',f'w{seed}-held-truth',1):b.w.truth.write(op.packet,expected_prior=op.expected_prior)
    _,_,q,_,_=law_facts(b.w,mem);after=measured(b,mem,q,g);before_coarsen=g.predictions(ALL);held_handles=g.state.handles
    stats=intern_stats(g.state);before_footprint=footprint(g);coarse=g.coarsen(0);after_footprint=footprint(g);grid_timing=timing(g);after_coarsen=g.predictions(ALL);np.testing.assert_array_equal(before_coarsen,after_coarsen)
    assert g.state.at(0)is held_handles[0] and g.state.at(1)is held_handles[1]
    if coarse['accepted']:
        np.testing.assert_array_equal(g.whole_values(0,ALL[OWN==0]),before_coarsen[OWN==0]);assert np.isnan(g.whole_values(0,ALL[OWN!=0])).all()
    else:assert np.isnan(g.whole_values(0,all_cells(0))).all()
    if mode=='incompatible':assert not coarse['accepted']
    # Revoke earlier inline child's actual independent guard red receipt.
    # Reference peer must rematerialize its exact bytes after repacking.
    h0,h1=g.state.at(0),g.state.at(1);before_revoke=g.predictions(ALL);s=child(b.guard_samples,route,0)[0];sid=s.tag+'-event-2.'+f'w{seed}-guard-cal-red'
    a,_=g.transact('guard',[Revoke(_receipt(b.guard.owner._active[sid][0]))]);assert a==[0]and not h0.current()and h1.current()and g.state.at(1)is h1
    assert not g.whole_current(0)and np.isnan(g.whole_values(0,all_cells(0))).all()
    np.testing.assert_array_equal(g.predictions(ALL[outside]),before_revoke[outside])
    revoke_stats=intern_stats(g.state);assert revoke_stats['references']<=max(0,stats['references']-int(stats['references']>0))
    p=packets(b.w,[s],0,mb,'related',f'w{seed}-guard-cal',2)[0];g.transact('guard',[p])
    if shared:r2=g.shared_admit(0);assert r2['accepted']
    else:r2=g.admit([0],force_layout=True,only=[0])
    assert g.state.at(0)is not None and not h0.current()and g.state.at(1)is h1 and h1.current()
    np.testing.assert_array_equal(g.predictions(ALL),before_revoke)
    c2=g.coarsen(0)
    if coarse['accepted']:assert c2['accepted']and g.whole_current(0)
    restore=measured(b,mem,q,g)
    lifecycle=None;unrelated=None
    if other_source is not None:unrelated=unrelated_source_conflict(g,other_source,other_prior,other_laws)
    if source is not None:lifecycle=source_conflict(g,b,source,prior,laws,mem,q,route,shared)
    final_modes={str(h.idx):g.proof_mode(h)for h in g.state.active_handles};assert final_modes==mode_before
    return dict(initial_heap=base_heap,initial_stats=base_stats,initial_modes=mode_before,final_modes=final_modes,initial_coarsen=initial_coarsen,delay=delay,
                target_ops=len(ops),guard_ops=len(guard_ops),admission=ad,explicit_alternative=alternative,shared=shared,stats=stats,coarsen=coarse,
                footprint_before_coarsen=before_footprint,footprint_after_coarsen=after_footprint,grid_timing=grid_timing,categorical_sha256=sha256(before_coarsen.astype('<f8').tobytes()).hexdigest(),final_categorical_sha256=sha256(g.predictions(ALL).astype('<f8').tobytes()).hexdigest(),after=after,restored=restore,old_sibling_exact=True,revoke_stats=revoke_stats,reissue=r2,coarsen_reissue=c2,old_stale=True,source_lifecycle=lifecycle,unrelated_source_lifecycle=unrelated,
                final_heap=g.size(),final_stats=intern_stats(g.state),whole_proof_bytes=len(whole_raw(g.state)),off_scope=exact_off_domain(g),
                target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True),target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard))

def run(rep,idx=0,mode='compatible',mixed=False,extended=False):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')]
    bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));sa_m=source_summary(ba,pa,ra);sb_m=source_summary(bb,pb,rb)
    ordinary=run_arm(rep+21,fa,fb,lib,HIDDEN[idx],mode,'ordinary',mixed=mixed,extended=extended)
    print(json.dumps(dict(progress=rep,arm='ordinary',skipped=ordinary.get('skipped'),coarsen=ordinary.get('coarsen',{}).get('accepted'),after=ordinary.get('after'))),file=sys.stderr,flush=True)
    gc.collect()
    shared=run_arm(rep+21,fa,fb,lib,HIDDEN[idx],mode,'shared',bb[0],pb,lb,mixed,extended,ba[0],pa,la)
    print(json.dumps(dict(progress=rep,arm='shared',skipped=shared.get('skipped'),shared=shared.get('shared'),coarsen=shared.get('coarsen',{}).get('accepted'),after=shared.get('after'))),file=sys.stderr,flush=True)
    return dict(rep=rep,mode=mode,mixed=mixed,extended=extended,hidden=HIDDEN[idx],ordinary=ordinary,shared=shared,source_a=sa_m,source_b=sb_m)
if __name__=='__main__':
    rep=int(sys.argv[1]);idx=int(sys.argv[2])if len(sys.argv)>2 else 0;mode=sys.argv[3]if len(sys.argv)>3 else 'compatible'
    print(json.dumps(run(rep,idx,mode,'mixed'in sys.argv,'extended'in sys.argv)),flush=True)
