"""Resource-rational conservative next-computation selection.
Single explicit caller objective: an independently verified conditional
clarification tree whose worst remaining candidate count <= target.
No identity, truth, fact promotion or optimality required. Synthetic utility:
1[threshold met] - .25 * metered_work/cap. No visit reward.
Frozen group-level pessimistic paired STOP-vs-REFINE protocol.
"""
from .benchmark_recurrent_reuse import _PrivateDepthState,_ISSUER,DepthOffer
from .benchmark_recurrent_diagnostics import load_core,bind_hkb_read,question_fixture,question_oracle,verify_tree
from .navigation_clarification import clarify_navigation,ClarificationBudget
from dataclasses import dataclass
from types import SimpleNamespace
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import math,json
PARTS={k:tuple(range(s,s+n)) for k,s,n in [('fit',367101,48),('cal',367401,12),('gate',367701,12),('held',368001,12)]}
CAPS=(16384,32768,65536)
FAMILIES=('random','balanced','same','source_conflict','mixed','trap')
HELD=('many_roles','multivalue','different_head','source_conflict','mixed','trap')
LAMBDA=.25;ALPHA=.05;RISK=.10
BUCKETS=tuple((a,b) for a in (0,1) for b in (0,1))
FEE=12
STATIC=('one_exact','one_greedy','cascade_third','cascade_half','cascade_two_thirds','analytic_half')

@dataclass(frozen=True)
class Case:
    owner:int;family:str;cap:int;depth:int;target:int;w:object;i:object;nav:object;menu:tuple;n:int;truth:int

def make(h,owner,kind,g,cap,part):
    n=8 if kind=='trap' else ((6,8,10)[(owner+g)%3] if part!='held' else (8,10,12)[(owner+g)%3])
    depth=2 if kind=='trap' or (owner+g)%2 else 3
    target=2 if kind=='trap' or (owner+g)%3 else 1
    w,i,nav,menu=question_fixture(h,owner*43+g,n,kind);subs=tuple(sorted(x.subject for x in nav.candidates if x.subject.startswith('s')))
    return Case(owner,kind,cap,depth,target,w,i,nav,menu,n,question_oracle(w,menu,subs,depth))

def accepted(x,c):
    return int(x is not None and x<=c.target)
def checked(c,tree,worst,method):
    assert tree is not None and len(tree.candidates)==c.n and verify_tree(c.w,c.menu,tree)==worst
    assert worst>=c.truth and (method!='bounded_exact' or worst==c.truth)
    return worst
def result(c,worst,work,**extra):
    assert 0<=work<=c.cap
    return {'accepted':accepted(worst,c),'qualified':int(worst is not None),'worst':worst if worst is not None else c.n,'work':work,'utility':accepted(worst,c)-LAMBDA*work/c.cap,**extra}
def one(b,c,method):
    z=clarify_navigation(b,c.w,c.i,c.nav,menu=c.menu,total_work_units=c.cap,method=method,limits=ClarificationBudget(max_depth=c.depth))
    assert not z.identity_verified and not z.execution_permitted and not z.write_permitted
    worst=checked(c,z.tree,z.conditional_worst_remaining,method) if z.final_current_pin_verified and z.tree_independently_verified else None
    return result(c,worst,z.work_units)

def equivalence_lower_bound(st,cap):
    """Same response-membership signature cannot be split by any authorized
    question, including unresolved wildcard handling. Charge all operations,
    no retained answer values, no proof of identity.
    """
    if st.parts is None:return 0,0
    work=0;sig={};branch_id=0
    def pay(n=1):
        nonlocal work
        if n>cap-work:raise RuntimeError('bound_budget')
        work+=n
    try:
        for s in st.candidates:pay();sig[s]=0
        for p in st.parts:
            branch_id+=1;pay()
            for s in p.unresolved_subjects:pay(2);sig[s]|=1<<branch_id
            for branch in p.observed_branches:
                branch_id+=1;pay()
                for s in branch.observed_subjects:pay(2);sig[s]|=1<<branch_id
        counts={}
        for s,v in sig.items():pay(2);counts[v]=counts.get(v,0)+1
        pay(len(counts));return max(counts.values(),default=1),work
    except RuntimeError:return 0,work

def cascade(b,c,split=(1,2),analytic=False,shadow=False,policy=None):
    state=_PrivateDepthState(_ISSUER,b,SimpleNamespace(qcase=(c.w,c.i,c.nav,c.menu,c.n)))
    first=state.advance(DepthOffer(c.depth,'greedy',c.cap*split[0]//split[1]));work=first.work
    worst=checked(c,first.tree,first.conditional_worst_remaining,'greedy') if first.qualified else None
    if first.status=='refused' or accepted(worst,c):return result(c,worst,work,switched=False,feedback=None)
    bound=0
    if analytic and first.qualified:
        bound,fee=equivalence_lower_bound(state,c.cap-work);work+=fee
        assert bound<=c.truth
        if bound>c.target:return result(c,worst,work,switched=False,feedback=None)
    # Learned action only after actual fully qualified prefix; no reward
    # for incomplete prefix, no speculative access to hidden topology.
    key=None
    if first.qualified and c.cap-work>=FEE and (shadow or policy):
        key=(int(worst-c.target>=2),int(c.cap-work<c.cap//3))
        work+=FEE
    if policy and key in policy:
        return result(c,worst,work,switched=True,feedback=None)
    before=work
    second=state.advance(DepthOffer(c.depth,'bounded_exact',max(0,c.cap-work)));work+=second.work
    if second.status=='refused':worst=None
    elif second.qualified:
        w2=checked(c,second.tree,second.conditional_worst_remaining,'bounded_exact');worst=w2 if worst is None else min(worst,w2)
    feedback=(key,accepted(worst,c), (work-before)/c.cap) if key is not None else None
    return result(c,worst,work,switched=False,feedback=feedback)

def cp_upper(success,total,alpha):
    """One-sided binomial Clopper-Pearson; unit is whole owner group.
    Assumes independent exchangeable owner-level Bernoulli event; held
    topology shift is outside guarantee and separately tested.
    """
    if total<=0 or success>=total:return 1.
    lo,hi=0.,1.
    for _ in range(60):
        p=(lo+hi)/2
        cdf=sum(math.comb(total,k)*p**k*(1-p)**(total-k) for k in range(success+1))
        if cdf>alpha:lo=p
        else:hi=p
    return hi

def learn(rows):
    groups=defaultdict(lambda:defaultdict(list));collection_work=0
    for c,ar in rows:
        r=ar['shadow_half'];collection_work+=r['work'];f=r['feedback']
        if f is not None:groups[f[0]][c.owner].append(f[1:])
    policy=set();diag={}
    # simultaneous 2 bounds per predefined bucket, owner group not row n
    alpha=ALPHA/(2*len(BUCKETS));fit_work=0
    for key in BUCKETS:
        gg=groups[key];n=len(gg);success=sum(any(a for a,_ in z) for z in gg.values());p=cp_upper(success,n,alpha)
        cost=sum(sum(c for _,c in z)/len(z) for z in gg.values())/n if n else 0
        lower=max(0.,cost-math.sqrt(math.log(1/alpha)/(2*n))) if n else 0.
        voc_upper=p-LAMBDA*lower;fit_work+=sum(len(z) for z in gg.values())*4+120
        # Conservative STOP override only if next computation has nonpositive
        # upper expected value AND whole-owner risk below explicit bound.
        ok=bool(n and p<=RISK and voc_upper<0)
        if ok:policy.add(key)
        diag[str(key)]={'owner_groups':n,'any_qualification_gain_groups':success,'risk_upper':p,'mean_cost':cost,'cost_lower':lower,'voc_upper':voc_upper,'supported_stop':ok}
    return frozenset(policy),diag,collection_work,fit_work

def panel(b,h,part,policy=None):
    rows=[]
    for owner in PARTS[part]:
        for g,kind in enumerate(HELD if part=='held' else FAMILIES):
            for cap in CAPS:
                c=make(h,owner,kind,g,cap,part)
                ar={'one_exact':one(b,c,'bounded_exact'),'one_greedy':one(b,c,'greedy'),
                    'cascade_third':cascade(b,c,(1,3)),'cascade_half':cascade(b,c),
                    'cascade_two_thirds':cascade(b,c,(2,3)),'analytic_half':cascade(b,c,analytic=True)}
                if part=='fit':ar['shadow_half']=cascade(b,c,analytic=True,shadow=True)
                if policy is not None:ar['pessimistic']=cascade(b,c,analytic=True,policy=policy)
                rows.append((c,ar))
    return rows

def summarize(rows,ps):
    return {p:{'accepted':sum(a[p]['accepted'] for _,a in rows),'qualified':sum(a[p]['qualified'] for _,a in rows),
               'work':sum(a[p]['work'] for _,a in rows),'utility':sum(a[p]['utility'] for _,a in rows),
               'switches':sum(a[p].get('switched',False) for _,a in rows),'queries':len(rows)} for p in ps}
def regress(rows,base,p):
    groups=defaultdict(lambda:[0,0,0.,0.])
    for c,a in rows:
        for key in (('owner',c.owner),('family',c.family),('cap',c.cap),('target',c.target),('depth',c.depth)):
            z=groups[str(key)];z[0]+=a[base]['accepted'];z[1]+=a[p]['accepted'];z[2]+=a[base]['utility'];z[3]+=a[p]['utility']
    return {k:z for k,z in groups.items() if z[1]<z[0] or z[3]<z[2]-1e-12}

def run(h):
    b=bind_hkb_read(h.read);fit=panel(b,h,'fit');policy,diag,cost,fit_work=learn(fit)
    cal=panel(b,h,'cal',policy if policy else None);cs=summarize(cal,STATIC);champ=max(STATIC,key=lambda p:(cs[p]['accepted'],cs[p]['utility'],-cs[p]['work']))
    if policy:
        q=summarize(cal,('pessimistic',))['pessimistic'];cal_ok=q['accepted']>=cs[champ]['accepted'] and q['utility']>cs[champ]['utility'] and not regress(cal,champ,'pessimistic')
    else:cal_ok=False
    g=panel(b,h,'gate',policy if cal_ok else None);held=panel(b,h,'held',policy if cal_ok else None)
    out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'actual pinned HKB single caller conditional ambiguity threshold, .25 work/cap synthetic utility; qualified partial tree not identity or threshold success; independent owner groups','parts':PARTS,'caps':CAPS,'alpha':ALPHA,'risk':RISK,'lambda':LAMBDA,'fit_shadow_dispatch_work':cost,'fit_model_declared_work':fit_work,'fit_bucket_diagnostics':diag,'fit_supported_stop_buckets':list(policy),'cal_static_champion':champ,'cal_learned_qualifies':cal_ok,'runtime_activation':False}
    for part,rr in [('fit',fit),('cal',cal),('gate',g),('held',held)]:
        ps=STATIC+(('shadow_half',) if part=='fit' else ())+(('pessimistic',) if 'pessimistic' in rr[0][1] else ())
        out[part]={'summary':summarize(rr,ps),'by_cap':{str(c):summarize([r for r in rr if r[0].cap==c],ps) for c in CAPS},'by_family':{c:summarize([r for r in rr if r[0].family==c],ps) for c in sorted({r[0].family for r in rr})},'analytic_vs_champ_regressions':regress(rr,champ,'analytic_half'),'learned_vs_champ_regressions':regress(rr,champ,'pessimistic') if 'pessimistic' in ps else {}}
    return out
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
