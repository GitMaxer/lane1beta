"""Finite metadata support acquisition for currently unidentified
unrestricted pair proposals. Combined actual fit+cal is selection-only;
final fit independently requalified without cal, guard labels never plan.
"""
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..purple_hkb_fast_tape_jan01.gate import Write
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_transfer_prior_jan01.fixture import authored
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slots,slot
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_triple_route_jan01.scope import certify_rows
from ..purple_hkb_patch_bank_jan01.bank import ALL
from .model import PAIR_UNRESTRICTED,axes_of,design,upper,support,tests
from .fixture import matrix
from .diagnostic import compare,held_diagnostic
def proposal(tape,guard,lib):
    td,_=tape.arrays(8);gd,_=guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,_=gd['validate'];a=slots(fx)==0;c=slots(cx)==0;g=slots(gx)==0
    x,y=fx[a],fy[a];z,q=cx[c],cy[c];v=gx[g];cells=all_cells(0);options=[];attempts=[]
    for f in range(lib.n):
        for axis,kind in PAIR_UNRESTRICTED:
            A=design(lib,f,axis,kind,x);C=design(lib,f,axis,kind,z);D=design(lib,f,axis,kind,cells);p=upper(lib,f,axis,kind,cells)
            _,fm=certify_rows(D,A,p);cb,cm=certify_rows(D,C,p);cs,_=support(z,0,axis,kind)
            if cb is None or not cs:continue
            # This is not the final fit: only candidate source acquisition
            # proposal. Cal coordinates remain separately authored and
            # never contribute coefficients to final independent proof.
            coef=np.linalg.lstsq(np.vstack((A,C)),np.concatenate((y,q))-.5,rcond=None)[0]
            fo,_,fe=tests(.5+A@coef,y);co,_,ce=tests(.5+C@coef,q)
            _,gm=certify_rows(D,design(lib,f,axis,kind,v),p)
            m=dict(family=f,axis=axis,kind=kind,params=p,fit_rank=fm.get('fit_rank'),fit_condition=fm.get('fit_condition'),cal_rank=cm.get('fit_rank'),guard_rank=gm.get('fit_rank'),fit_error=fe,cal_error=ce,fit_span=fm['ok'],guard_span=gm['ok'])
            attempts.append(m)
            if fo and co and not fm['ok']:options.append((p,-(fm.get('fit_rank')or 0),ce,f,axis,kind,m))
    if not options:return None,attempts
    *_,f,axis,kind,m=min(options,key=lambda z:z[:6]);return (f,axis,kind,x,z,v,m),attempts

def eligible_union(lib,f,axis,kind,current,pool):
    cells=all_cells(0);D=design(lib,f,axis,kind,cells);p=upper(lib,f,axis,kind,cells);out={}
    for part in ('fit','guard'):
        x=np.vstack((current[part],np.asarray(pool,dtype=int).reshape(-1,6)))if pool else current[part]
        _,m=certify_rows(D,design(lib,f,axis,kind,x),p);s,sm=support(x,0,axis,kind,part=='fit')
        out[part]=dict(span=m,support=sm,ok=m['ok']and s)
    return out

def choose(lib,f,axis,kind,current,pool,limit=8):
    cells=all_cells(0);D=design(lib,f,axis,kind,cells);p=upper(lib,f,axis,kind,cells);remaining=list(sorted(pool));out={'fit':[],'guard':[]};metrics={}
    def robust(A):
        s=np.linalg.svd(A,compute_uv=False);r=int(np.sum(s/s[0]>=1e-4))if len(s)and s[0]else 0
        return r,float(s[r-1]/s[0])if r else 0.
    for part in ('fit','guard'):
        x=np.asarray(current[part],dtype=int);A=design(lib,f,axis,kind,x);hist=[]
        while len(out['fit'])+len(out['guard'])<limit:
            _,m=certify_rows(D,A,p);s,sm=support(x,0,axis,kind,part=='fit')
            if m['ok']and s:break
            if not remaining:break
            need=set(tuple(z)for z in sm.get('missing_phase_joint',[]))if part=='guard'else set()
            axes=axes_of(axis);rows=design(lib,f,axis,kind,np.asarray(remaining));rank0,_=robust(A);best=None
            for z,row in zip(remaining,rows):
                r,c=robust(np.vstack((A,row)));score=(tuple(z[k]for k in (0,)+axes)in need,r,c)
                if best is None or score>best[0]:best=(score,z,row)
            score,z,row=best;remaining.remove(z);out[part].append(z);A=np.vstack((A,row));x=np.vstack((x,z));hist.append(dict(cell=z,rank_before=rank0,rank_after=score[1],condition=score[2]))
        _,m=certify_rows(D,A,p);s,sm=support(x,0,axis,kind,part=='fit');metrics[part]=dict(span=m,support=sm,ok=m['ok']and s,steps=hist)
    return out,metrics

def acquire(b,g,fa,mem,q,screen=True):
    t=perf_counter();p,attempts=proposal(g.tape,g.guard,g.state.library)
    if p is None:return dict(state='no observed proposal for missing rank',attempts=attempts)
    f,axis,kind,x,z,v,m=p;pool=b.eligible_pool
    if not pool:return dict(state='no eligible independent source addresses',proposal=m,attempts=attempts)
    current={'fit':x,'guard':v};lib=g.state.library;before=g.predictions(ALL[slots(ALL)!=0]);old=g.base.state.handles
    union=eligible_union(lib,f,axis,kind,current,pool);pick,metrics=choose(lib,f,axis,kind,current,pool)
    result=dict(state='metadata support not certifiable',proposal=m,attempts=attempts,pool=len(pool),picked=pick,metadata=metrics,eligible_union=union,wall_ms=(perf_counter()-t)*1000)
    if not all(q['ok']for q in metrics.values()):return result
    assert len(set(z for p in pick.values()for z in p))==sum(map(len,pick.values()))
    # Passive metadata same counts only (no source author/target outcome).
    rng=np.random.default_rng(b.w.seed+333);order=[pool[int(j)]for j in rng.permutation(len(pool))];k=0;passive={}
    D=design(lib,f,axis,kind,all_cells(0));u=upper(lib,f,axis,kind,all_cells(0))
    for part in ('fit','guard'):
        n=len(pick[part]);coords=order[k:k+n];k+=n;x0=np.vstack((current[part],np.asarray(coords).reshape(-1,6)))if n else current[part]
        _,q0=certify_rows(D,design(lib,f,axis,kind,x0),u);passive[part]=q0
    result['passive_metadata']=passive
    # Actual new independently authored source IDs reserved but not
    # registered as facts before planning. Exact owner/current source token
    # and no-history heads checked immediately before actual writes.
    tokens=(g.tape.token,g.guard.token);ops_count=0;new=[]
    for part in ('fit','guard'):
        assert g.current()and (g.tape.token is tokens[0]if part=='fit'else g.guard.token is tokens[1]),'stale support eligibility'
        owner=b.gate.owner if part=='fit'else b.guard.owner;prefix=f'w{b.w.seed}-pair-support-{part}';ops=[]
        for z in pick[part]:
            name=''.join(map(str,z));tag=f'w{b.w.seed}-pair-support-{part}-{name}'
            assert all(f'{tag}-{j}'in owner._anchors for j in range(4))
            assert all(f'{tag}-event-{j}.{prefix}-{grp}'not in owner._atlas._heads for j in range(3)for grp in ('red','blue'))
            s=author(b.w,Address(z,'fit'if part=='fit'else'validate',name),DOMAINS[0],'structured')
            s=authored(b.w,s,matrix(b.w,fa,z,b.mode,b.hidden_pair),'related',s.partition,'pair-support-'+part);assert s.tag==tag
            new.append(s)
            for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
                for grp in ('red','blue'):
                    ops.append(Write(paired(s.tag+'-event-'+str(j),prefix+'-'+grp,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j)),None))
        for j in range(0,len(ops),60):
            affected,_=g.transact('target'if part=='fit'else'guard',ops[j:j+60]);assert not affected
        ops_count+=len(ops)
    assert ops_count>0
    for i,h in enumerate(old):
        if h is not None:assert g.base.state.at(i)is h and h.current()
    np.testing.assert_array_equal(g.predictions(ALL[slots(ALL)!=0]),before)
    cap=g.admit('unrestricted_pair',proof_screen=screen)
    diag,m=compare(g.tape,g.guard,lib);actual=held_diagnostic(diag,mem,b.w,q,lib,g.tape,g.guard)
    result.update(state='actual source support acquired',receipts=ops_count,packed_admission=cap,standalone_diagnostic=m,actual=actual,exact_unaffected=True)
    return result
