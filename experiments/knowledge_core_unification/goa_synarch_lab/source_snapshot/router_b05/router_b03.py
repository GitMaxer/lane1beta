#!/usr/bin/env python3
"""B03 observed provenance-aware corroboration within extra-depth probe budget."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, statistics, time
from pathlib import Path
import numpy as np
from l1 import World,Query,Meter,PRI,CTX
from router_b02 import (build_panel,fit_score,ood_fit,fit_lambda,choose_all,
                        DEPTHS,Observed,run_observed)

CHECKS=('none','repeat_same','alt_allow_alias','independent_one','independent_all')

def alias_family(w,c,p):
    return (c+p+w.seed%3)%4==0

def source_root(w,sid):
    f=w.source[sid];p=f.role if f.role<PRI else (f.role-PRI)//2
    # Public declared lineage: unique record IDs are not independence IDs.
    if alias_family(w,f.context,p):return f'alias:{f.context}:{p}'
    form='direct' if f.role<PRI else f'primitive{(f.role-PRI)%2}'
    return f'root:{f.context}:{p}:{form}'

def roots(w,sids):
    return {source_root(w,sid)for sid in sids}

def observed_slot(w,c,s,r):
    verified={}
    for f in w.observed[c,s,r]:
        if f.verified:verified.setdefault(f.obj,[]).append(f.source)
    if len(verified)!=1:return None,()
    obj,ids=next(iter(verified.items()));return obj,tuple(ids)

def fit_reliability(worlds):
    """Only direct/composed observed overlap, not truth or hidden source flags."""
    stats={};counts={'independent_pairs':0,'aliased_pairs':0,'independent_agree':0,'independent_disagree':0,'aliased_agree':0,'aliased_disagree':0}
    for w in worlds:
        for c in range(CTX):
            for s in w.calibration:
                for r in range(PRI):
                    direct,ds=observed_slot(w,c,int(s),r)
                    mid,aa=observed_slot(w,c,int(s),PRI+2*r)
                    if direct is None or mid is None:continue
                    end,bb=observed_slot(w,c,mid,PRI+2*r+1)
                    if end is None:continue
                    droot,aroot=roots(w,ds),roots(w,aa+bb)
                    independent=not bool(droot&aroot);tag='independent' if independent else 'aliased'
                    same=direct==end
                    counts[tag+'_pairs']+=1;counts[tag+('_agree' if same else '_disagree')]+=1
                    if independent:
                        for k in droot|aroot:
                            v=stats.setdefault(k,[0,0]);v[0]+=int(same);v[1]+=1
    # Agreement score is symmetric, not truth/reliability attribution.
    fitted={k:{'agree':a,'count':n,'score':(a+1)/(n+2)}for k,(a,n) in sorted(stats.items())}
    return fitted,counts

@dataclasses.dataclass
class Extended:
    observed:Observed
    mode:str
    base_prefix:int
    triggered:bool
    check_status:str
    check_probes:int=0
    metadata_reads:int=0
    independently_corroborated_steps:int=0
    aliased_alt_steps:int=0
    attempted_steps:int=0
    total_steps:int=0

def initial(meter,w,q):
    node=q.start;cert=[];ref=''
    for r in q.roles:
        obj,cc,state=meter.inspect(node,r)
        if state=='missing':
            a,b=PRI+2*r,PRI+2*r+1
            mid,c1,s1=meter.inspect(node,a)
            if s1=='ok':obj,c2,s2=meter.inspect(mid,b);cc=c1+c2;state=s2
            else:obj=None;cc=();state=s1
        if state!='ok':ref=state;break
        cert.append(cc);node=obj
    return node,tuple(cert),ref

def step_info(w,cert,q,reliability):
    steps=[];metadata=0
    for role,ss in zip(q.roles,cert,strict=True):
        fs=[w.source[sid]for sid in ss];metadata+=len(ss)
        rr=roots(w,ss);metadata+=len(ss) # explicit source root labels
        risk=float(max(1-reliability.get(k,{'score':.5})['score']for k in rr))
        # FIT world-level average lookup costs, not hidden per-query inventory.
        alt_cost=(max(1.,w.fanout[q.context,PRI+2*role])+max(1.,w.fanout[q.context,PRI+2*role+1])) if len(ss)==1 else max(1.,w.fanout[q.context,role])
        steps.append(dict(role=role,start=fs[0].subject,end=fs[-1].obj,refs=ss,
                          oldroots=rr,risk=risk,cost=float(alt_cost),direct=len(ss)==1))
    # A direct proof may have an independent alternative. A composed proof
    # already observed the missing direct slot, so repeating it cannot add evidence.
    steps.sort(key=lambda x:(not x['direct'],-x['risk']/max(x['cost'],1),x['role'],x['start']))
    return steps,metadata

def alt_check(meter,w,step,mode):
    """Budgeted alternate path, no hidden target. Returns status/root access count."""
    s=step['start'];r=step['role'];want=step['end'];meta=0
    if mode=='repeat_same':
        if step['direct']:
            val,ss,state=meter.inspect(s,r)
        else:
            mid,a,state=meter.inspect(s,PRI+2*r)
            if state!='ok':return state,0
            val,b,state=meter.inspect(mid,PRI+2*r+1);ss=a+b
    elif step['direct']:
        mid,a,state=meter.inspect(s,PRI+2*r)
        if state!='ok':return state,0
        val,b,state=meter.inspect(mid,PRI+2*r+1);ss=a+b
    else:
        # Direct missing was already observed during original refinement.
        return 'known_missing',0
    if state!='ok':return state,0
    if val!=want:return 'disagreement',0
    newroots=roots(w,ss);meta=len(ss)
    if newroots&step['oldroots']:
        return 'aliased',meta
    return 'independent',meta

def run_extended(w,q,budget,mode,reliability):
    t=time.perf_counter_ns();meter=Meter(w,q,int(budget));node,cert,ref=initial(meter,w,q)
    prefix=meter.work.probes;proof=len(cert)==len(q.roles);trigger=proof and prefix>16
    if trigger:assert int(budget)==24
    check_status='not_triggered';meta=ind=aliased=attempt=0
    kind='proof' if proof else 'abstain' if ref=='conflict' else 'hypothesis'
    answer=node if proof else None
    if trigger:
        if mode=='none':check_status='unchecked'
        else:
            steps,meta=step_info(w,cert,q,reliability)
            todo=steps if mode=='independent_all' else steps[:1]
            status=[]
            for step in todo:
                attempt+=1
                s,m=alt_check(meter,w,step,mode);meta+=m;status.append(s)
                ind+=int(s=='independent');aliased+=int(s=='aliased')
                if s in ('conflict','disagreement'):
                    kind='abstain';answer=None;check_status=s;break
                admitted=s=='independent' or (mode in ('repeat_same','alt_allow_alias') and s=='aliased')
                if not admitted:
                    kind='hypothesis';answer=node;check_status=s;break
            else:
                check_status='fully_independent' if mode=='independent_all' else ('local_independent' if ind else 'aliased_accepted_invalid_control')
            # Full-path check requires every step. Local check is not full proof independence.
    check_probes=meter.work.probes-prefix
    geo=meter.geometry()
    if not proof and kind=='hypothesis':
        answer=geo;kind='hypothesis' if geo is not None else 'abstain'
    meter.work.elapsed_ns=time.perf_counter_ns()-t
    obs=Observed(answer,kind,cert,ref,meter.work,prefix)
    assert meter.work.probes==int(budget)
    assert meter.work.edge_reads+meter.work.empty_reads+meter.work.geo_reads==int(budget)
    return Extended(obs,mode,prefix,trigger,check_status,check_probes,meta,ind,aliased,attempt,len(q.roles))

def compute_truth(gold,q):
    node=q.start
    for r in q.roles:node=int(gold[q.context,r,node])
    return node

def shifted_truth(w,variant,fraction=.08):
    """Evaluation-only paired shared stale-source fault, exactly same observations."""
    gold=w.gold.copy();rng=np.random.default_rng(w.seed+9182371+(0 if variant=='alias_correlated' else 17))
    changed=0;families=0
    for c in range(CTX):
        for p in range(PRI):
            if (variant=='alias_correlated')!=alias_family(w,c,p):continue
            families+=1;a,b=PRI+2*p,PRI+2*p+1
            chosen=rng.permutation(w.n)[:2*int(fraction*w.n/2)]
            x,y=chosen[::2],chosen[1::2]
            gold[c,a,x],gold[c,a,y]=gold[c,a,y].copy(),gold[c,a,x].copy()
            gold[c,p]=gold[c,b,gold[c,a]]
            changed+=int(np.sum(gold[c,p]!=w.gold[c,p]))
            # Every exact per-role target multiset stays identical.
            assert np.array_equal(np.sort(gold[c,a]),np.sort(w.gold[c,a]))
            assert np.array_equal(np.sort(gold[c,p]),np.sort(w.gold[c,p]))
    return gold,dict(families=families,changed_primary_mapping=changed,eligible_primary_rows=families*w.n)

def obs_digest(w):
    # No hidden gold, all observable fact and linkage metadata.
    h=hashlib.sha256()
    for key,rows in sorted(w.observed.items()):
        h.update(repr((key,tuple((f.source,f.obj,f.verified,source_root(w,f.source))for f in rows))).encode())
    return h.hexdigest()

def from_observed(a,mode='no_check'):
    return Extended(a,mode,a.prefix,a.kind=='proof' and a.prefix>16,
                    'unchecked' if a.kind=='proof' and a.prefix>16 else 'not_triggered',total_steps=0)

def quota_downgrade(none,independent,seed):
    """Blind matched proof-retention count, no target. Preserve action quotas."""
    new=list(none);eligible=[i for i,a in enumerate(none)if a.triggered]
    downgraded=sum(a.triggered and a.observed.kind=='hypothesis' for a in independent)
    abstained=sum(a.triggered and a.observed.kind=='abstain' for a in independent)
    rng=np.random.default_rng(seed);picked=rng.permutation(eligible)[:downgraded+abstained]
    for j,i in enumerate(picked):
        a=none[int(i)];kind='hypothesis' if j<downgraded else 'abstain'
        obs=dataclasses.replace(a.observed,kind=kind,answer=a.observed.answer if kind=='hypothesis'else None)
        new[int(i)]=dataclasses.replace(a,observed=obs,mode='quota_downgrade',check_status='random_'+kind)
    return new

def output_signature(rows):
    return hashlib.sha256(repr(tuple((r.observed.answer,r.observed.kind,r.observed.cert,r.check_status,r.observed.work.probes)for r in rows)).encode()).hexdigest()

def score_rows(w,qs,rows,gold):
    out={}
    def add(k,v):out[k]=out.get(k,0)+v
    for q,r in zip(qs,rows):
        a=r.observed;target=compute_truth(gold,q);correct=a.answer==target
        valid=a.kind=='proof' and w.certificate_check(q,a.answer,a.cert)
        util=(1. if valid and correct else -2.)if a.kind=='proof' else ((.4 if correct else -.5)if a.kind=='hypothesis' else 0.)
        group='simple'if len(q.roles)==1 else 'complex'
        for k,v in (('queries',1),('utility',util),('correct',int(correct)),
          ('proof_correct',int(valid and correct)),('false_proof',int(a.kind=='proof' and not(valid and correct))),
          ('certificate_valid',int(valid)),('correct_hypothesis',int(a.kind=='hypothesis'and correct)),
          ('wrong_hypothesis',int(a.kind=='hypothesis'and not correct)),('abstain',int(a.kind=='abstain')),
          ('extra_trigger',int(r.triggered)),('extra_proof_correct',int(r.triggered and valid and correct)),
          ('extra_false_proof',int(r.triggered and a.kind=='proof' and not(valid and correct))),
          ('extra_correct_hypothesis',int(r.triggered and a.kind=='hypothesis'and correct)),
          ('extra_wrong_hypothesis',int(r.triggered and a.kind=='hypothesis'and not correct)),
          ('extra_abstain',int(r.triggered and a.kind=='abstain')),('check_probes',r.check_probes),
          ('source_metadata_reads',r.metadata_reads),('independent_steps',r.independently_corroborated_steps),
          ('aliased_steps',r.aliased_alt_steps),('attempted_steps',r.attempted_steps),
          ('check_'+r.check_status,1),(f'{group}_queries',1),(f'{group}_utility',util),
          (f'{group}_false_proof',int(a.kind=='proof'and not(valid and correct))),
          (f'{group}_correct',int(correct)),('productive_prefix',r.base_prefix+r.check_probes)):
            add(k,v)
        for k,v in dataclasses.asdict(a.work).items():add(k,v)
    assert out['probes']==len(qs)*16
    return out

def plan_rows(p,model,guard,lam,reliability):
    """Everything observable is computed/frozen before scoring any truth."""
    plans,info=choose_all(p,model,guard,lam);w=p['w'];qs=p['queries'];rows={}
    for name in ('fixed_refine16','unguarded_depth','protected_depth','guarded_depth','static_depth_heuristic'):
        rows[name]=[from_observed(row[int(j)])for row,j in zip(p['results'],plans[name])]
    assignment=plans['guarded_depth']
    for mode in CHECKS:
        rows['guarded_'+mode]=[run_extended(w,q,DEPTHS[j],mode,reliability)for q,j in zip(qs,assignment)]
    # Actual no-check executable matches B02 observed code, except timing.
    for a,b in zip(rows['guarded_none'],rows['guarded_depth']):
        assert (a.observed.answer,a.observed.kind,a.observed.cert,a.base_prefix)==(b.observed.answer,b.observed.kind,b.observed.cert,b.base_prefix)
    for i in range(8):
        key=f'guarded_quota_shuffle_{i}'
        rows[key]=[from_observed(row[int(j)])for row,j in zip(p['results'],plans[key])]
    rows['guarded_random_downgrade_quota']=quota_downgrade(rows['guarded_none'],rows['guarded_independent_one'],w.seed+79521)
    for name,rs in rows.items():
        assert sum(a.observed.work.probes for a in rs)==16*len(qs)
        if name.startswith('guarded_') or name in ('fixed_refine16','protected_depth','static_depth_heuristic'):
            for q,a,b in zip(qs,rs,rows['fixed_refine16']):
                if len(q.roles)==1:
                    assert (a.observed.answer,a.observed.kind,a.observed.cert,a.observed.work.probes)==(b.observed.answer,b.observed.kind,b.observed.cert,b.observed.work.probes)
    info['observable_sha256']=obs_digest(w)
    info['policy_output_hashes']={k:output_signature(v)for k,v in rows.items()}
    return rows,info

def pooled(per):
    names=next(iter(per.values()))['policies'].keys();out={}
    for name in names:
        d={}
        for p in per.values():
            for k,v in p['policies'][name].items():d[k]=d.get(k,0)+v
        for g in ('simple','complex'):
            d[f'{g}_mean_utility']=d[f'{g}_utility']/max(1,d[f'{g}_queries'])
        d['mean_utility']=d['utility']/d['queries']
        d['accuracy']=d['correct']/d['queries']
        d['mean_us']=d['elapsed_ns']/d['queries']/1e3
        out[name]=d
    return out

def contrast(per,a,b):
    v=np.asarray([p['policies'][a]['utility']/p['policies'][a]['queries']-
                  p['policies'][b]['utility']/p['policies'][b]['queries']for p in per.values()])
    rng=np.random.default_rng(2027010227)
    boot=v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1)
    return dict(mean_delta=float(v.mean()),wins=int((v>1e-10).sum()),ties=int((np.abs(v)<=1e-10).sum()),
                worlds=len(v),bootstrap_world_95ci=np.quantile(boot,[.025,.975]).tolist(),per_world_delta=v.tolist())

def clean(o):
    if isinstance(o,dict):return {k:clean(v)for k,v in o.items()if k not in ('elapsed_ns','mean_us','elapsed_seconds','sha256')}
    if isinstance(o,list):return [clean(v)for v in o]
    return o

def campaign(side=20,dim=64,qcount=384,nfit=12,nheld=12,ndrift=12,seed=2027010227):
    t=time.perf_counter();ss=np.random.SeedSequence(seed).generate_state(nfit+nheld+ndrift)
    sets=[list(map(int,ss[:nfit])),list(map(int,ss[nfit:nfit+nheld])),list(map(int,ss[nfit+nheld:]))]
    fit=[build_panel(s,side,dim,qcount,False,True)for s in sets[0]]
    model=fit_score(fit);guard=ood_fit(fit);lam,grid=fit_lambda(fit,model)
    reliability,relcounts=fit_reliability([p['w']for p in fit]);del fit
    pops={label:{}for label in ('held','drift','alias_correlated','hidden_correlated')}
    for label,seeds in zip(('held','drift'),sets[1:]):
        for seed_ in seeds:
            p=build_panel(seed_,side,dim,qcount,label=='drift',False);w=p['w']
            rows,info=plan_rows(p,model,guard,lam,reliability)
            # All actions and output signatures frozen before any truth read.
            variants=[(label,w.gold,{'families':0,'changed_primary_mapping':0,'eligible_primary_rows':0})]
            if label=='held':
                for name in ('alias_correlated','hidden_correlated'):
                    gg,c=shifted_truth(w,name);variants.append((name,gg,c))
            for name,gold,c in variants:
                pops[name][str(seed_)]=dict(diagnostics=info,truth_shift=c,
                    policies={k:score_rows(w,p['queries'],v,gold)for k,v in rows.items()})
    result=dict(scope='detached synthetic B03 source corroboration; observed-only FIT, truth eval only',
        params=dict(side=side,entities=side*side,dim=dim,queries_per_world=qcount,nfit=nfit,nheld=nheld,ndrift=ndrift,seed=seed,hidden_swap_fraction=.08),
        seeds=dict(zip(('fit','held','drift'),sets)),fit=dict(lambda_value=lam,lambda_grid=grid,
        agreement=reliability,agreement_counts=relcounts,ood_threshold=guard['threshold'],weights=model.tolist()))
    for name,per in pops.items():
        pool=pooled(per);pairs={}
        for m in CHECKS:
            k='guarded_'+m
            for b in ('fixed_refine16','guarded_none','guarded_random_downgrade_quota'):
                if k!=b:pairs[k+'_minus_'+b]=contrast(per,k,b)
        guardcounts={};truthcounts={}
        for w in per.values():
            for k,v in w['diagnostics'].items():
                if isinstance(v,int):guardcounts[k]=guardcounts.get(k,0)+v
            for k,v in w['truth_shift'].items():truthcounts[k]=truthcounts.get(k,0)+v
        result[name]=dict(worlds=per,pooled=pool,paired_contrasts=pairs,guard_counts=guardcounts,truth_shift_counts=truthcounts,
          quota_shuffle_mean=float(np.mean([v['mean_utility']for k,v in pool.items()if k.startswith('guarded_quota_shuffle_')])))
    for name in ('alias_correlated','hidden_correlated'):
        for seed_,p in result[name]['worlds'].items():
            assert p['diagnostics']['observable_sha256']==result['held']['worlds'][seed_]['diagnostics']['observable_sha256']
            assert p['diagnostics']['policy_output_hashes']==result['held']['worlds'][seed_]['diagnostics']['policy_output_hashes']
    result['elapsed_seconds']=time.perf_counter()-t
    result['sha256']=hashlib.sha256(json.dumps(clean(result),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--side',type=int,default=20);a.add_argument('--dim',type=int,default=64);a.add_argument('--queries',type=int,default=384)
    a.add_argument('--fit-worlds',type=int,default=12);a.add_argument('--held-worlds',type=int,default=12);a.add_argument('--drift-worlds',type=int,default=12)
    a.add_argument('--seed',type=int,default=2027010227);a.add_argument('--out',type=Path,default=Path('confirm.json'));z=a.parse_args()
    r=campaign(z.side,z.dim,z.queries,z.fit_worlds,z.held_worlds,z.drift_worlds,z.seed)
    z.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print('FIT observed',r['fit']['agreement_counts'],'guard',r['fit']['ood_threshold'])
    for name in ('held','drift','alias_correlated','hidden_correlated'):
        print(name,r[name]['guard_counts'],r[name]['truth_shift_counts'])
        for k,v in r[name]['pooled'].items():
            if 'shuffle' in k:continue
            print(k,'utility',round(v['mean_utility'],6),'acc',round(v['accuracy'],6),'proof',v['proof_correct'],
                  'falseproof',v['false_proof'],'extra',v['extra_trigger'],'extra_falseproof',v['extra_false_proof'],
                  'check_probes',v['check_probes'],'probes',v['probes'])
        print('quota',r[name]['quota_shuffle_mean'])
    print('sha256',r['sha256'],'elapsed',r['elapsed_seconds'])
if __name__=='__main__':main()
