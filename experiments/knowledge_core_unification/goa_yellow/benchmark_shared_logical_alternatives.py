"""Fresh actual HKB shared declaration vs exact per-candidate lookup.

Optional offline paired static route learner; FIT/CAL disjoint, GATE/HELD
never tune. Actual certified alternative/complete/invariant results and
charged work only. No deployment or identity inference.
"""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import json
try:
    from .shared_logical_alternatives import read_shared_logical_alternatives,SHARED_POLICIES
    from .logical_alternatives import read_logical_alternatives
    from .benchmark_logical_alternatives import make,FAMILIES,CAPS,run_case
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
except ImportError:
    from shared_logical_alternatives import read_shared_logical_alternatives,SHARED_POLICIES
    from logical_alternatives import read_logical_alternatives
    from benchmark_logical_alternatives import make,FAMILIES,CAPS,run_case
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read

PARTS={k:tuple(range(s,s+(6 if k in ('fit','cal') else 3))) for k,s in [('fit',341101),('cal',341401),('gate',341701),('held',342001)]}
POLICIES=('sequential','fair','shared_sequential','shared_fair')
FEE=32

def run_shared(b,c,cap,p):
    w,t,nav,pc,rank,expected,invariant=c
    if pc>cap:return {'work':cap,'qualified':0,'complete':0,'invariant':0,'nav_complete':0,'unsafe':0,'nav_work':0,'logical_work':0,'dispatch_work':0,'declaration_work':0}
    r=read_shared_logical_alternatives(b,w,t,nav,budget=cap-pc,policy=p)
    assert r.work+pc<=cap and not r.identity_verified and not r.execution_permitted and not r.write_permitted
    qualified=0
    if r.selected_batch_complete:assert tuple((a.subject,a.zone,a.score) for a in r.alternatives)==rank
    for a in r.alternatives:
        assert not a.identity_verified and not a.execution_permitted and not a.write_permitted
        if a.logical_read is not None:
            assert a.logical_read.primary_qualified and (a.status,a.values)==expected[a.subject],(p,a.subject,a.status,a.values,expected[a.subject]);qualified+=1
        else:assert not a.values
        rows=w.lookup(t.pin.context,a.subject,t.navigation.request.roles[0]);assert tuple((x.id,x.source,x.context) for x in a.head_observations)==tuple((x.key,x.source,x.scope) for x in rows)
    if r.invariant_conditional_values:assert r.every_candidate_qualified and r.selected_batch_complete and r.invariant_conditional_values==invariant
    return {'work':pc+r.work,'qualified':qualified,'complete':int(r.every_candidate_qualified),'invariant':int(bool(r.invariant_conditional_values)),'nav_complete':int(r.selected_batch_complete),'unsafe':0,'nav_work':r.navigation_work,'logical_work':r.logical_work,'dispatch_work':r.dispatch_work+r.aggregate_work,'declaration_work':r.declaration_work}

def arm(b,c,cap,p):
    if p.startswith('shared'):return run_shared(b,c,cap,p)
    return run_case(b,c,cap,p)|{'declaration_work':0}

def feature(c,cap):
    # Pre-action declared immutable batch length & catalog cardinality only;
    # neither actual candidate hit count nor source/fact/topology/outcome.
    _,t,nav,*_=c
    return (len(nav.candidates)//3,min(4,len(t.laws)//24),cap)

def score(r):return (r['complete'],r['qualified'],r['invariant'],-r['work'])
def aggregate(rr,p):return {k:sum(r[4][p][k] for r in rr) for k in ('work','qualified','complete','invariant','nav_complete','unsafe','nav_work','logical_work','dispatch_work','declaration_work')}
def good(a,b):return all(a[k]>=b[k] for k in ('qualified','complete','invariant')) and a['work']<=b['work']

def panel(b,h,part):
    sizes=(2,4) if part!='held' else (3,5);rows=[];cases=[]
    for seed in PARTS[part]:
        for f in FAMILIES:
            for n in sizes:
                c=make(b,h,seed,f,n);version=c[0].version
                for cap in CAPS:
                    a={p:arm(b,c,cap,p) for p in POLICIES};assert c[0].version==version
                    rows.append((seed,f,n,cap,a,feature(c,cap)));cases.append(c)
    return rows,cases

def train(fit,champion):
    grouped=defaultdict(list)
    for r in fit:grouped[r[5]].append(r)
    table={};supported=0
    for k,rr in grouped.items():
        if len(rr)<8 or len({x[0] for x in rr})<2:continue
        supported+=1;base=aggregate(rr,champion)
        candidates=[(p,aggregate(rr,p)) for p in POLICIES if p!=champion]
        approved=[]
        for p,a in candidates:
            if not base['qualified'] or not a['qualified'] or not good(a,base) or not (a['qualified']>base['qualified'] or a['complete']>base['complete'] or a['invariant']>base['invariant'] or a['work']+FEE*len(rr)<base['work']):continue
            groups=defaultdict(list)
            for r in rr:groups['owner:'+str(r[0])].append(r);groups['family:'+r[1]].append(r)
            if any(any(aggregate(rs,p)[z]<aggregate(rs,champion)[z] for z in ('qualified','complete','invariant')) for rs in groups.values()):continue
            approved.append((p,a))
        if approved:table[k]=max(approved,key=lambda x:score(x[1]))[0]
    return table,supported

def debit_run(b,c,cap,p):
    if cap<=FEE:return arm(b,c,0,p)|{'work':cap,'model_fee':cap}
    r=arm(b,c,cap-FEE,p);r['work']+=FEE;r['model_fee']=FEE
    assert r['work']<=cap;return r

def validate_cal(b,rows,cases,table,champion):
    group=defaultdict(list);cost=0
    for r,c in zip(rows,cases):
        p=table.get(r[5]);
        if p is None:continue
        x=debit_run(b,c,r[3],p);group[r[5]].append((r,x));cost+=x['work']
    out={};details={}
    for k,rr in group.items():
        if len(rr)<8 or len({r[0] for r,_ in rr})<2:continue
        a={z:sum(x[z] for _,x in rr) for z in ('qualified','complete','invariant','work')};base={z:sum(r[4][champion][z] for r,_ in rr) for z in a}
        # Every observed owner and intent family within this bin noninferior
        # in verified quality (cost aggregate), no training transfer assumption.
        sub={}
        for r,x in rr:
            for key in ('owner:'+str(r[0]),'family:'+r[1]):
                g=sub.setdefault(key,[0]*6)
                for i,z in enumerate(('qualified','complete','invariant')):g[2*i]+=r[4][champion][z];g[2*i+1]+=x[z]
        safe=bool(a['qualified'] and base['qualified'] and good(a,base) and all(all(v[i+1]>=v[i] for i in (0,2,4)) for v in sub.values()) and a!=base)
        details[str(k)]={'candidate':table[k],'champion':base,'candidate_result':a,'passed':safe}
        if safe:out[k]=table[k]
    return out,details,cost

def regressions(rows,control,challenger):
    groups={}
    for seed,f,n,cap,a,_ in rows:
        for k in ('owner:'+str(seed),'family:'+f,'n:'+str(n),'cap:'+str(cap),'background:'+str(seed%3)):
            g=groups.setdefault(k,[0]*6)
            for i,z in enumerate(('qualified','complete','invariant')):g[2*i]+=a[control][z];g[2*i+1]+=a[challenger][z]
    return {k:v for k,v in groups.items() if any(v[i+1]<v[i] for i in (0,2,4))}

def run(h):
    b=bind_hkb_read(h.read);panels={p:panel(b,h,p) for p in ('fit','cal')}
    cal,_=panels['cal'];champion=max(POLICIES,key=lambda p:score(aggregate(cal,p)))
    fit,_=panels['fit'];table,supported=train(fit,champion);safe,cal_details,cal_work=validate_cal(b,*panels['cal'],table,champion)
    # Freeze all choices before any GATE/HELD actual outcomes are generated.
    panels.update({p:panel(b,h,p) for p in ('gate','held')})
    out={'source_sha256':sha256(Path(__file__).with_name('shared_logical_alternatives.py').read_bytes()).hexdigest(),'static_champion':champion,'fit_supported_bins':supported,'fit_switch_bins':len(table),'cal_approved_bins':len(safe),'cal_validation_work':cal_work,'cal_details':cal_details,'fit_declared_table_arithmetic_work':len(fit)*len(POLICIES)*8,'fit_pair_collection_work':sum(sum(r[4][p]['work'] for p in POLICIES) for r in fit),'parts':PARTS,'policy_inference_fee':FEE,'scope':'actual pinned HKB independent selected logical alternatives and shared declaration admission; offline static route learning only'}
    for part,(rows,cases) in panels.items():
        if part in ('gate','held'):
            for r,c in zip(rows,cases):
                # No model cost when empty; if any switches retained, charge
                # lookup on every query for fair actual end-to-end comparison.
                r[4]['learned']=debit_run(b,c,r[3],safe.get(r[5],champion)) if safe else r[4][champion]|{'model_fee':0}
        pol=POLICIES+(('learned',) if part in ('gate','held') else ())
        out[part]={'summary':{p:aggregate(rows,p)|{'queries':len(rows),'intents':sum(r[2] for r in rows)} for p in pol},'by_cap':{str(c):{p:aggregate([r for r in rows if r[3]==c],p) for p in pol} for c in CAPS},'by_family':{f:{p:aggregate([r for r in rows if r[1]==f],p) for p in pol} for f in FAMILIES},'regressions_shared_vs_sequential':regressions(rows,'sequential','shared_sequential'),'regressions_shared_fair_vs_sequential':regressions(rows,'sequential','shared_fair')}
        if part in ('gate','held'):out[part]['learner_regressions']=regressions(rows,champion,'learned')
    out['learned_enabled']=False # readiness/negative only, no runtime admission
    g=out['gate'];held=out['held'];out['learned_gate_pass']=bool(safe and good(g['summary']['learned'],g['summary'][champion]) and not g['learner_regressions'] and g['summary']['learned']!=g['summary'][champion] and good(held['summary']['learned'],held['summary'][champion]) and not held['learner_regressions'])
    return out
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
