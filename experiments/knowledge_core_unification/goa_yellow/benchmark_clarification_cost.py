"""Group-held upper cost calibration for one exact conditional clarification.
Same bounded_exact operation; no truth/threshold reward or route selection.
Actual full independent current certificate, reference cap grid and replay at
measured work; censoring -> infinite upper residual; not a hard guarantee.
"""
from .benchmark_recurrent_diagnostics import load_core,bind_hkb_read,question_fixture,question_oracle,verify_tree
from .navigation_clarification import clarify_navigation,ClarificationBudget
from dataclasses import dataclass
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
import math,json
PARTS={k:tuple(range(s,s+n)) for k,s,n in [('fit',369101,24),('cal',369401,24),('gate',369701,12),('held',370001,12)]}
FAMILIES=('balanced','random','same','source_conflict','mixed','many_roles')
HELD=('different_head','multivalue','mixed','source_conflict','many_roles','trap')
CAPS=(8192,16384,32768,65536,131072)
POOL=(32768,65536,131072)
REF=CAPS[-1]
ALPHA=.1
METHODS=('full','fair','fixed','shape_proportional','shape_upper','model_upper')
@dataclass
class Case:
    owner:int;family:str;w:object;i:object;nav:object;menu:tuple;depth:int;n:int;truth:int
    target:int|None=None;ref_tree:object=None;grid:tuple=();ref_work:int=0;reason:str='';replay_work:int=0;regressions:int=0
def fixture(h,owner,kind,g,part):
    if kind=='trap':n=8
    elif kind=='many_roles':n=(10,12,16)[(owner+g)%3]
    else:n=((6,8,10) if part!='held' else (8,12,16))[(owner+g)%3]
    depth=2 if kind=='trap' else (2+(owner+g)%2 if kind!='many_roles' else 3+(owner+g)%2)
    w,i,nav,menu=question_fixture(h,owner*41+g,n,kind);subs=tuple(sorted(x.subject for x in nav.candidates if x.subject.startswith('s')))
    return Case(owner,kind,w,i,nav,menu,depth,n,question_oracle(w,menu,subs,depth))
def execute(b,c,cap):
    if cap<=0:return None,0,'zero_budget'
    z=clarify_navigation(b,c.w,c.i,c.nav,menu=c.menu,total_work_units=cap,method='bounded_exact',limits=ClarificationBudget(max_depth=c.depth))
    assert 0<=z.work_units<=cap and not z.identity_verified and not z.execution_permitted and not z.write_permitted
    qualified=z.final_current_pin_verified and z.tree_independently_verified and z.optimal_conditional_minimax
    if qualified:
        assert len(z.tree.candidates)==c.n and verify_tree(c.w,c.menu,z.tree)==z.conditional_worst_remaining==c.truth
        return z.tree,z.work_units,z.status
    assert z.tree is None
    return None,z.work_units,z.status+':'+z.reason
def collect(b,h,part):
    rows=[]
    for owner in PARTS[part]:
        for g,kind in enumerate(HELD if part=='held' else FAMILIES):
            c=fixture(h,owner,kind,g,part);grids=[];tree=None;prev=False
            for cap in CAPS:
                t,w,reason=execute(b,c,cap);grids.append((cap,t is not None,w,reason))
                if prev and t is None:c.regressions+=1
                prev=t is not None
                if t is not None:
                    if tree is not None and tree!=t:c.regressions+=1
                    tree=t
            c.grid=tuple(grids);c.ref_work=grids[-1][2];c.reason=grids[-1][3]
            if tree is not None and grids[-1][1] and not c.regressions and len({g[2] for g in grids if g[1]})==1:
                # Replay at measured reference work; do NOT assume it is
                # sufficient just because larger reference budget qualified.
                t,w,reason=execute(b,c,c.ref_work);c.replay_work=w
                if t==tree and w==c.ref_work:c.target=c.ref_work;c.ref_tree=t
                else:c.regressions+=1;c.reason='measured_cost_replay_mismatch:'+reason
            rows.append(c)
    return rows
def shape(c):
    # Caller-declared batch/menu lengths and max depth only, never actual
    # selected candidates, hidden slot cardinalities or fact values.
    return 128*len(c.nav.candidates)+24*len(c.nav.candidates)*len(c.menu)+8*(len(c.menu)**c.depth)
def bucket(c):
    return 'compact' if len(c.nav.candidates)<=30 and len(c.menu)<=6 and c.depth<=3 else 'extended'
def features(c):
    return (1.,math.log1p(len(c.nav.candidates)),math.log1p(len(c.menu)),float(c.depth),sum(q.source_group is not None for q in c.menu)/max(1,len(c.menu)))
def feature_fee(c,method):
    return 4+2*len(c.menu)+32 if method=='model' else 10
def solve(a,y):
    # Tiny deterministic ridge linear model only; offline declared fit
    # operations recorded, no library/runtime dependency.
    n=len(y);m=[list(r)+[v] for r,v in zip(a,y)]
    for j in range(n):
        piv=max(range(j,n),key=lambda i:abs(m[i][j]));m[j],m[piv]=m[piv],m[j];v=m[j][j]
        if abs(v)<1e-12:raise ValueError('singular ridge')
        m[j]=[x/v for x in m[j]]
        for k in range(n):
            if k!=j:
                z=m[k][j];m[k]=[x-z*t for x,t in zip(m[k],m[j])]
    return tuple(r[-1] for r in m)
def fit(rows):
    a=[[0.]*5 for _ in range(5)];y=[0.]*5;ratios=[];work=0
    for c in rows:
        work+=feature_fee(c,'model')+feature_fee(c,'shape')
        if c.target is None:continue # censored labels never impute exact cost
        x=features(c);z=math.log(c.target);ratios.append(c.target/shape(c))
        for i in range(5):
            y[i]+=x[i]*z
            for j in range(5):a[i][j]+=x[i]*x[j]
        work+=60
    for i in range(5):a[i][i]+=.1 if i else .001
    model=solve(a,y);scale=sorted(ratios)[len(ratios)//2];work+=500+len(ratios)*max(1,len(ratios).bit_length())
    return model,scale,work
def point(c,method,model,scale):
    if method=='shape':return max(1.,shape(c)*scale)
    return max(1.,math.exp(min(30.,sum(x*y for x,y in zip(features(c),model)))))
def calibrate(rows,model,scale):
    out={};work=0
    for method in ('shape','model'):
        groups=defaultdict(dict)
        for c in rows:
            p=point(c,method,model,scale);work+=feature_fee(c,method)+3
            # Censored or nonmonotonic label is unresolved; +inf cannot
            # artificially produce finite upper prediction.
            r=math.inf if c.target is None else math.log(c.target/p)
            k=bucket(c);groups[k][c.owner]=max(groups[k].get(c.owner,-math.inf),r)
        out[method]={}
        for k,gg in groups.items():
            n=len(gg);rank=math.ceil((n+1)*(1-ALPHA));q=sorted(gg.values())[rank-1] if rank<=n else math.inf;work+=n*max(1,n.bit_length())
            out[method][k]={'groups':n,'rank':rank,'censored_groups':sum(not math.isfinite(z) for z in gg.values()),'offset':None if not math.isfinite(q) else q}
    return out,work
def upper(c,method,model,scale,cal):
    z=cal.get(method,{}).get(bucket(c),{}).get('offset')
    if z is None:return None,0 # disabled regime, no numerical predictor
    fee=feature_fee(c,method)
    p=math.ceil(point(c,method,model,scale)*math.exp(z))
    return (p if 0<p<=REF else None),fee

def prediction_panel(b,rows,model,scale,cal):
    out={}
    for method in ('shape','model'):
        by=defaultdict(Counter);g=defaultdict(list)
        for c in rows:
            p,fee=upper(c,method,model,scale,cal);k=bucket(c);r=Counter({'queries':1,'feature_work':fee,'known_target':int(c.target is not None),'reference_censored':int(c.target is None)})
            if p is None:r['abstain']=1
            else:
                r['finite']=1
                # Current exact actual execution at proposed predicted grant
                # validates feasibility independent of measured-cost label.
                tree,w,_=execute(b,c,p);r['prediction_trial_work']=w;r['actual_complete']=int(tree is not None)
                if c.target is None:r['finite_on_censored']=1;r['covered_known_or_conservative']=0
                else:
                    cover=int(p>=c.target);r['covered_known_or_conservative']=cover;r['over_alloc']=max(0,p-c.target);r['under_alloc']=max(0,c.target-p)
                    if tree is not None:assert tree==c.ref_tree
                g[(k,c.owner)].append(r['covered_known_or_conservative'])
            by[k].update(r)
        total=Counter()
        for k,r in by.items():
            total.update(r);r['finite_owner_groups']=sum(1 for (bk,_),v in g.items() if bk==k and v);r['all_finite_covered_owner_groups']=sum(all(v) for (bk,_),v in g.items() if bk==k and v)
        total['finite_owner_groups']=sum(r['finite_owner_groups'] for r in by.values());total['all_finite_covered_owner_groups']=sum(r['all_finite_covered_owner_groups'] for r in by.values())
        out[method]={'total':dict(total),'by_bucket':{k:dict(r) for k,r in by.items()}}
    return out

def pooled(b,rows,method,total,model,scale,cal):
    rem=total;result=Counter();fam=Counter()
    for j,c in enumerate(rows):
        if rem<=0:
            if c.target is not None:result['known_under_alloc']+=c.target
            result['unattempted']+=1
            continue
        remaining=len(rows)-j;fee=0
        if method=='full':grant=rem
        elif method=='fair':grant=rem//remaining
        elif method=='fixed':grant=min(rem,total//len(rows))
        elif method=='shape_proportional':
            fee=10*remaining
            if fee>rem:grant=0;fee=rem
            else:grant=(rem-fee)*shape(c)//sum(shape(t) for t in rows[j:])
        else:
            p,fee=upper(c,'shape' if method=='shape_upper' else 'model',model,scale,cal)
            if fee>rem:fee=rem;p=None
            if p is None:result['abstain']+=1;grant=(rem-fee)//remaining
            elif p>rem-fee:result['unfunded_prediction_fallback']+=1;grant=(rem-fee)//remaining
            else:grant=p
        assert 0<=fee<=rem and 0<=grant<=rem-fee
        rem-=fee;result['feature_work']+=fee
        tree,w,reason=execute(b,c,grant);rem-=w;result['operation_work']+=w;result['attempted']+=int(grant>0);result['allocated']+=grant
        if tree is not None:
            result['qualified']+=1;fam[c.family]+=1
            if c.ref_tree is not None:assert tree==c.ref_tree
        if c.target is not None:
            result['known_over_alloc']+=max(0,grant-c.target);result['known_under_alloc']+=max(0,c.target-grant)
        assert rem>=0
    result['work']=total-rem;result['queries']=len(rows);result['not_qualified']=len(rows)-result['qualified'];result['unused']=rem
    assert result['work']==result['feature_work']+result['operation_work']
    return dict(result)|{'by_family':dict(fam)}
def summarize_pool(b,rows,model,scale,cal):
    gg=defaultdict(list)
    for c in rows:gg[c.owner].append(c)
    out={}
    for cap in POOL:
        agg={m:Counter() for m in METHODS};families={m:Counter() for m in METHODS}
        for owner,cases in gg.items():
            # fixed caller order rotated by owner, independent of observed cost
            j=owner%len(cases);cases=cases[j:]+cases[:j]
            for m in METHODS:
                r=pooled(b,cases,m,cap,model,scale,cal);families[m].update(r.pop('by_family'));agg[m].update(r)
        out[str(cap)]={m:dict(agg[m])|{'by_family':dict(families[m])} for m in METHODS}
    return out
def run(h):
    b=bind_hkb_read(h.read);fitrows=collect(b,h,'fit');model,scale,fw=fit(fitrows);calrows=collect(b,h,'cal');cal,cw=calibrate(calrows,model,scale)
    out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'actual pinned HKB bounded_exact conditional clarification completion cost, qualified independent replay not identity, no route activation; synthetic logical budgets','parts':PARTS,'caps':CAPS,'pool_caps':POOL,'alpha':ALPHA,'model':model,'shape_scale':scale,'fit_declared_work':fw,'calibration_declared_work':cw,'calibration':cal,'runtime_activation':False}
    for part in ('fit','cal','gate','held'):
        rr=fitrows if part=='fit' else calrows if part=='cal' else collect(b,h,part)
        out[part]={'collection':{'cases':len(rr),'complete_target':sum(c.target is not None for c in rr),'censored_or_invalid':sum(c.target is None for c in rr),'grid_regressions':sum(c.regressions for c in rr),'grid_work':sum(z[2] for c in rr for z in c.grid),'cost_replay_work':sum(c.replay_work for c in rr),'reference_reasons':dict(Counter(c.reason for c in rr)),'grid_qualified':{str(k):sum(z[1] for c in rr for z in c.grid if z[0]==k) for k in CAPS}},
                   'prediction':prediction_panel(b,rr,model,scale,cal),'pool':summarize_pool(b,rr,model,scale,cal) if part!='fit' else {}}
    return out
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
