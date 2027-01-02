"""Adaptive stage allocation on already-paid verified incremental interval.

No hidden future oracle features or fact values. Actual FIT counterfactual
session replay, owner-group/drift sequences, strict comparison to fixed
hybrid, exact one-shot and analytical budget-safe stop/refine frontier.
"""
from __future__ import annotations
from collections import Counter,defaultdict,deque
from dataclasses import dataclass
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path
import math,random,json
try:
    from .incremental_interval_delta import _issue_trusted_current_graph
    from .incremental_interval import audit_interval_state
    from .interval_budget_frontier import _frontier_from_verified_step,IntervalUtility
    from .benchmark_incremental_interval import fixture,run_case,load_actual
    from .benchmark_clique_routing import independent_pairs,exact_oracle
    from .fact_compatibility import fact_graph
    from .hkb_direct import bind_hkb_read
except ImportError:
    from incremental_interval_delta import _issue_trusted_current_graph
    from incremental_interval import audit_interval_state
    from interval_budget_frontier import _frontier_from_verified_step,IntervalUtility
    from benchmark_incremental_interval import fixture,run_case,load_actual
    from benchmark_clique_routing import independent_pairs,exact_oracle
    from anytime_snapshot.fact_compatibility import fact_graph
    from anytime_snapshot.hkb_direct import bind_hkb_read

SEEDS={k:tuple(range(s,s+6)) for k,s in [('fit',258101),('cal',258311),('gate',258701),('held',259209)]}
FACTORS=(20,60,200,600)
ACTIONS=('stop','direct','mid16','mid32','mid48','mid64')
STATIC=('one_exact','one_cover','one_root','fixed_three','gap_stop','frontier')
MODELS=('mean','conservative')
LENGTH=6
BASE=(('cycle_join','mixed'),('functional_buckets','dense'),('source_alias','cycle_chord'),('paired_cycles','chain'))
HELD=(('triangle_tail','source_split_cycle'),('duplicate_cycle','mixed_functional'),('source_split_cycle','dense'),('triangle_tail','paired_cycles'))

def new_fixture(core,seed,task,family,n):
    if family not in ('triangle_tail','source_split_cycle','duplicate_cycle','mixed_functional'):
        return fixture(core,seed,task,family,n)
    rng=random.Random(seed*619+task);entities={f'x{i}':'T' for i in range(n+1)};obs=[]
    for i in range(n):
        if family=='source_split_cycle':
            a,b,p,s=f'x{i}',f'x{(i+1)%n}','r',f's{i%3}'
        elif family=='triangle_tail':
            base=(i//3)*3;stop=min(base+3,n);a,b,p,s=f'x{i}',f'x{base+(i-base+1)%(stop-base)}','r',f's{base//3}'
        elif family=='duplicate_cycle':
            j=i//2;a,b,p,s=f'x{j}',f'x{(j+1)%((n+1)//2)}','r',f's{i%2}'
        else:a,b,p,s='x0',f'x{(i//3)%max(2,n//6)}',f'f{i%3}',f's{i%2}'
        obs.append((a,p,b,s))
    rng.shuffle(obs)
    roles=tuple(core.Role(p,'T','T',family=='mixed_functional') for p in sorted({p for _,p,_,_ in obs}))
    w=core.Map(entities,roles,tuple(core.Fact(f'f{i:04d}','C',a,p,b,s) for i,(a,p,b,s) in enumerate(obs)))
    keys=tuple(f.key for f in w.facts);c=SimpleNamespace(world=w,keys=keys)
    ids,yes,no=independent_pairs(c);opt=exact_oracle(yes)
    fg=fact_graph(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=keys,
                  budget=n+n*(n-1)//2,build_budget=10**8,constructor='selected')
    assert fg.complete and fg.build_receipt.ok and fg.graph.ids==ids
    assert all(fg.graph.rows[i]==sum(1<<j for j in yes[i]) and fg.graph.forbidden[i]==sum(1<<j for j in no[i]) for i in range(n))
    return w,fg,opt,fg.work+fg.build_receipt.work

def measured(step,goal,n):
    if step is None or not step.ok or not step.final_verified:return (0,0,0.,n)
    gap=step.upper-step.lower
    return (int(gap<=goal),int(gap==0),float(gap<=goal)+.25*(1-gap/max(1,n)),gap)

def start(binding,w,fg,cap):
    token=object();s=_issue_trusted_current_graph(binding,w,fg,token=token,total_budget=cap)
    first=s.advance_hybrid(w,token=token,budget=min(cap//3,24*fg.graph.size))
    return s,token,first

def debit(session,w,token,fee):
    """Private benchmark resource debit only, cannot modify proof/graph/state.
    Lower the future session cap by already charged controller work so middle
    final escrow never counts resources already spent on routing."""
    if type(fee) is not int or fee<0 or not session._identity(w,session._fg,token) or fee>session._cap-session._used:
        return False
    session._cap-=fee
    return True

def execute_action(s,w,token,first,action,cap,external_fee=0,mid_budget=None):
    if not debit(s,w,token,external_fee):return first,first.total_work,0
    used=first.total_work;calls=0;n=s._graph.size
    if first.ok and first.final_verified and (first.lower==first.upper or action=='stop'):
        return first,used+external_fee,calls
    if action.startswith('mid') or action=='middle':
        chunk=mid_budget if action=='middle' else int(action[3:])*n
        allowance=min(chunk,max(0,cap-used-external_fee))
        if allowance:
            mid=s.advance_hybrid(w,token=token,budget=allowance);calls+=1;used=mid.total_work
            if mid.ok and mid.final_verified and mid.lower==mid.upper:return mid,used+external_fee,calls
    rem=cap-used-external_fee
    if rem<=0:return first,used+external_fee,calls
    final=s.advance_final_hybrid(w,token=token,budget=rem);calls+=1
    return final,final.total_work+external_fee,calls

def feature(first,goal,n,remaining,history):
    z=first.state if first.ok else None
    gap=n if z is None else z.upper-z.lower
    gains=[x[0] for x in history];costs=[x[1] for x in history]
    hgain=0 if not gains else 1 if sum(gains)/len(gains)<.05 else 2 if sum(gains)/len(gains)<.5 else 3
    hcost=0 if not costs else min(3,int(4*sum(costs)/len(costs)))
    return (min(n//16,4),min(4,gap*5//max(1,n)),goal==0,
            0 if z is None else {'greedy':1,'color':2,'branch':3}[z.phase],
            0 if z is None else min(4,len(z.splits)//8),min(5,remaining//max(1,20*n)),hgain,hcost)

def levels(k):return (k,k[:6],(k[1],k[2],k[3],k[5]),(k[1],k[2],k[5]),(k[2],k[5]),())
MODEL_FEE=10+len(ACTIONS)*14

def train(rows):
    out=defaultdict(lambda:[0,0.,0.,0.,set()]);work=0
    for owner,k,actions in rows:
        for xx in levels(k):
            for m,(gain,c) in actions.items():
                a=out[xx,m];a[0]+=1;a[1]+=gain;a[2]+=gain*gain;a[3]+=c;a[4].add(owner);work+=5
    return dict(out),work

def predict(k,m,tab,conservative):
    for xx in levels(k):
        a=tab.get((xx,m))
        if a and a[0]>=12 and len(a[4])>=3:
            n,g,gg,c,_=a;mu=g/n;var=max(0.,gg/n-mu*mu)
            return mu-(1.28*math.sqrt(var/n) if conservative else 0)-.1*c/n
    return -1.

def score_final(w,fg,opt,step,goal,work,cap,bw,fee,calls):
    n=fg.graph.size;acc,exact,qual,gap=measured(step,goal,n)
    if step and step.ok:
        assert step.lower<=opt<=step.upper
        if step.lower==step.upper:assert step.final_verified
    assert work<=cap
    return dict(accepted=acc,exact=exact,valid=int(step is not None and step.ok and step.final_verified),quality=qual,gap=gap,
                work=bw+work,incremental_work=work,build_work=bw,fee=fee,calls=calls,unsafe=0)

def run_policy(binding,episode,method,table=None,collector=None,owner=None):
    history=deque(maxlen=3);rows=[];training_work=0
    for w,fg,opt,bw,cap,goal in episode:
        n=fg.graph.size
        if method.startswith('one_'):
            a=run_case(binding,w,fg,opt,bw,cap,{'one_exact':'incremental_once','one_cover':'cover','one_root':'root_opt'}[method])
            # Same independent final state classification; interval tolerance
            # is caller-specific, not algorithm choice.
            gap=a['gap'];valid=a['valid'];acc=int(valid and gap<=goal)
            qual=float(acc)+.25*(1-gap/n) if valid else 0.
            rows.append(dict(accepted=acc,exact=a['exact'],valid=valid,quality=qual,gap=gap,
                    work=a['work'],incremental_work=a['incremental_work'],build_work=bw,fee=0,calls=a['calls'],unsafe=0))
            continue
        s,token,first=start(binding,w,fg,cap);remaining=cap-first.total_work
        pre=measured(first,goal,n)[2]
        if first.ok and first.final_verified and first.lower==first.upper:
            rows.append(score_final(w,fg,opt,first,goal,first.total_work,cap,bw,0,1))
            history.append((0.,0.));continue
        if collector is not None and remaining>MODEL_FEE+16:
            acts={}
            for action in ACTIONS:
                if action=='stop' and not (first.ok and first.final_verified):continue
                t,tt,p=start(binding,w,fg,cap)
                assert (p.state,p.lower,p.upper,p.final_verified,p.total_work)==(first.state,first.lower,first.upper,first.final_verified,first.total_work)
                z,work,calls=execute_action(t,w,tt,p,action,cap,MODEL_FEE)
                training_work+=work
                acts[action]=(measured(z,goal,n)[2]-pre,(work-first.total_work)/cap)
            collector.append((owner,feature(first,goal,n,remaining,history),acts))
        fee=0;mid=None
        if method=='fixed_three':action='middle';mid=min(cap//3,48*n)
        elif method=='gap_stop':
            action='stop' if first.ok and first.final_verified and first.upper-first.lower<=goal else 'middle'
            mid=min(cap//3,48*n);fee=2 if remaining>=2 else 0
        elif method=='frontier':
            adv=_frontier_from_verified_step(s,w,token,first,IntervalUtility(goal),cap,remaining,min(cap//3,48*n))
            fee=adv.fee;action=adv.action;mid=adv.middle_budget
            if action=='direct_final':action='direct'
        else:
            if remaining<=MODEL_FEE+8:
                action='direct'
            else:
                fee=MODEL_FEE;k=feature(first,goal,n,remaining,history)
                options=ACTIONS if first.ok and first.final_verified else tuple(x for x in ACTIONS if x!='stop')
                preds={m:(0. if m=='stop' else predict(k,m,table,method=='conservative')) for m in options}
                action=max(options,key=lambda m:(preds[m],m=='direct',m))
                # Unsupported context: deterministic direct final, not blind stop.
                if all(m=='stop' or preds[m]==-1. for m in options):action='direct'
        z,work,calls=execute_action(s,w,token,first,action,cap,fee,mid)
        rows.append(score_final(w,fg,opt,z,goal,work,cap,bw,fee,calls+1))
        history.append((measured(z,goal,n)[2]-pre,(work-first.total_work)/cap))
    return rows,training_work

def episodes(core,part):
    families=HELD if part=='held' else BASE
    for seed in SEEDS[part]:
        for ei,(before,after) in enumerate(families):
            for factor in FACTORS:
                n=(19,35,67)[(seed+ei)%3] if part=='held' else (13,25,65)[(seed+ei)%3]
                goal=0 if (seed+ei)%2==0 else max(1,n//8)
                out=[]
                for j in range(LENGTH):
                    family=before if j<LENGTH//2 else after
                    w,fg,opt,bw=new_fixture(core,seed*100+ei*10+j,j+17*n,family,n)
                    out.append((w,fg,opt,bw,n*factor,goal))
                yield str(seed),ei,factor,goal,tuple(out)

def sum_rows(rows):
    return {k:sum(r[k] for r in rows) for k in ('accepted','exact','valid','quality','gap','work','incremental_work','build_work','fee','calls','unsafe')}|{'queries':len(rows)}

def run(core):
    binding=bind_hkb_read(core.read);samples=[];model={};parts={};raw={};fit_data=fit_work=0
    for part in SEEDS:
        rr=[]
        for owner,ei,factor,goal,episode in episodes(core,part):
            if part=='fit':
                for policy in ('fixed_three','frontier'):
                    out,w=run_policy(binding,episode,policy,collector=samples,owner=owner)
                    fit_data+=w+sum(r['incremental_work'] for r in out)
            else:
                a={m:run_policy(binding,episode,m,model)[0] for m in (*STATIC,*MODELS)}
                rr.append((owner,ei,factor,goal,a))
        if part=='fit':model,fit_work=train(samples);continue
        raw[part]=rr;parts[part]={m:sum_rows([r for z in rr for r in z[4][m]]) for m in (*STATIC,*MODELS)}
    by_intent={p:{i:{m:sum_rows([r for z in rr if (z[3]==0)==(i=='exact') for r in z[4][m]]) for m in (*STATIC,*MODELS)} for i in ('exact','interval')} for p,rr in raw.items()}
    baselines={};candidates={}
    for i,cal in by_intent['cal'].items():
        baselines[i]=max(STATIC,key=lambda m:(cal[m]['accepted'],cal[m]['quality'],-cal[m]['work']))
        candidates[i]=max(MODELS,key=lambda m:(cal[m]['accepted'],cal[m]['quality'],-cal[m]['work']))
    composite={}
    for p,rr in raw.items():
        composite[p]={name:sum_rows([r for z in rr for r in z[4][pol['exact' if z[3]==0 else 'interval']]]) for name,pol in (('static',baselines),('candidate',candidates))}
    g=composite['gate'];groups={}
    for owner,ei,factor,goal,a in raw['gate']:
        i='exact' if goal==0 else 'interval';baseline=baselines[i];candidate=candidates[i]
        for k in ('owner:'+owner,'template:'+str(ei),'factor:'+str(factor),'intent:'+i):
            z=groups.setdefault(k,[0,0,0.,0.,0,0]);z[0]+=sum(r['accepted'] for r in a[baseline]);z[1]+=sum(r['accepted'] for r in a[candidate]);z[2]+=sum(r['quality'] for r in a[baseline]);z[3]+=sum(r['quality'] for r in a[candidate]);z[4]+=sum(r['valid'] for r in a[baseline]);z[5]+=sum(r['valid'] for r in a[candidate])
    a,b=g['static'],g['candidate']
    admit=b['accepted']>=a['accepted'] and b['quality']>=a['quality'] and b['valid']>=a['valid'] and all(z[1]>=z[0] and z[3]+1e-9>=z[2] and z[5]>=z[4] for z in groups.values()) and b['incremental_work']+fit_work<.98*a['incremental_work']
    return {'parts':parts,'by_intent':by_intent,'composite':composite,'drift_second_half':{p:{m:sum_rows([r for z in rr for r in z[4][m][LENGTH//2:]]) for m in (*STATIC,*MODELS)} for p,rr in raw.items()},
      'seeds':SEEDS,'cap_factors':FACTORS,'episode_length':LENGTH,'fit_labels':len(samples),'model_bins':len(model),'fit_work':fit_work,'fit_data_work':fit_data,
      'cal_baseline':baselines,'cal_candidate':candidates,'gate_regressing_groups':{k:v for k,v in groups.items() if v[1]<v[0] or v[3]+1e-9<v[2] or v[5]<v[4]},
      'admitted':admit,'selected':candidates if admit else baselines,
      'source_pins':{p:sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ('incremental_interval.py','incremental_interval_delta.py','interval_budget_frontier.py','benchmark_incremental_interval.py')},
      'scope':'actual immutable current HKB compatibility graphs, independently qualified interval and full final audit; explicit caller tolerance/precision utility, synthetic resource caps only; no native/fact authority'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
