#!/usr/bin/env python3
"""B04 independent external evidence channel, bounded proposal-only acquisition."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, statistics, time
from pathlib import Path
from types import MappingProxyType
import numpy as np
from l1 import World,Query,PRI,CTX
from router_b02 import (run_observed,context_diagnostics,ood_fit,ood_score,observed_both)
from router_b03 import shifted_truth,obs_digest
K=4
SOURCES=('A','B','C','D')
ROOTS=('R0','R0','R1','R2')
# Public experiment model; policy is not given these rates.
AV=np.array([[.94,.88,.84,.77],[.86,.94,.90,.76],[.94,.81,.78,.91],[.81,.85,.95,.88]])
ER=np.array([[.10,.14,.06,.19],[.13,.09,.07,.17],[.08,.14,.12,.06],[.16,.13,.05,.09]])

def uniform(*key):
    h=hashlib.blake2b(repr(tuple(key)).encode(),digest_size=8).digest()
    return int.from_bytes(h,'big')/2**64

@dataclasses.dataclass(frozen=True)
class Measurement:
    observation_id:str
    source:int
    root:str
    context:int
    subject:int
    role:int
    value:int|None

class Channel:
    """Only generator can access latent truth; policy receives Measurement."""
    def __init__(self,w,current,shared=False,shifted=False,null=False):
        self._truth=current;self._stale=w.gold;self._seed=w.seed;self._n=w.n
        self._shared=shared;self._shifted=shifted;self._null=null
        self.requests=0
    def measure(self,c,s,r,source):
        self.requests+=1
        assert 0<=c<CTX and 0<=s<self._n and 0<=r<PRI and 0<=source<len(SOURCES)
        key=(self._seed,'B04',c,s,r)
        avail=float(AV[c,source])*(.62 if self._shifted else 1.)
        err=min(.9,float(ER[c,source])+(.24 if self._shifted else 0.))
        # Availability is exact-paired across independent/shared families.
        # All sources have same marginal fault probability by construction;
        # correlation changes only joint fault draws and wrong-alternative key.
        root='shared' if self._shared else ROOTS[source]
        current=int(self._truth[c,r,s]);stale=int(self._stale[c,r,s])
        absent=self._null or uniform(*key,'availability',source)>=avail
        if absent:value=None
        elif uniform(*key,'fault',root)<err:
            if stale!=current:value=stale
            else:
                other=int(uniform(*key,'wrong',root)*(self._n-1));value=other+int(other>=current)
        else:value=current
        oid=hashlib.sha256(repr((*key,source,value)).encode()).hexdigest()[:20]
        return Measurement(oid,source,ROOTS[source],c,s,r,value)

class ObservationWorld:
    """Explicit read-only inference view; no gold/truth/drift/settings fields."""
    __slots__=('seed','side','n','dim','coords','freq','embedding','calibration',
               'coverage','coherence','fanout','offset','grid_offsets','observed','source')
    def __init__(self,w):
        for name in ('seed','side','n','dim'):
            setattr(self,name,getattr(w,name))
        for name in ('coords','freq','embedding','calibration','coverage','coherence','fanout','offset'):
            v=np.asarray(getattr(w,name)).view();v.flags.writeable=False;setattr(self,name,v)
        self.grid_offsets=tuple(w.grid_offsets)
        self.observed=MappingProxyType(w.observed);self.source=MappingProxyType(w.source)
    def embed(self,coord):
        z=2*np.pi*np.asarray(coord)@self.freq.T/self.side
        return np.concatenate([np.cos(z),np.sin(z)],axis=-1)/np.sqrt(self.dim//2)
    def prediction(self,q):
        c=q.context;ds=[]
        for r in q.roles:
            a,b=PRI+2*r,PRI+2*r+1
            if (self.coverage[c,r]*self.coherence[c,r] >=
                self.coverage[c,a]*self.coverage[c,b]*self.coherence[c,a]*self.coherence[c,b]):
                ds.append(self.offset[c,r])
            else:ds.append(self.offset[c,a]+self.offset[c,b])
        return (self.coords[q.start]+np.sum(ds,axis=0))%self.side

class MeasurementPort:
    """Measurement-only capability; public request count, no source internals."""
    __slots__=('_observe','requests')
    def __init__(self,channel):
        self._observe=channel.measure;self.requests=0
    def measure(self,c,s,r,source):
        self.requests+=1
        return self._observe(c,s,r,source)

def audit_reference(w,c,s,r):
    d,ds,a,as_=observed_both(w,c,s,r)
    if ds=='conflict' or as_=='conflict':return None
    if ds=='ok' and as_=='ok':return d if d==a else None
    if ds=='ok':return d
    if as_=='ok':return a
    return None

def pilot(w,channel,nsubjects=12):
    """Same bounded external pilot shared by all arms; observed references only."""
    before=channel.requests
    rates=[];rows=[]
    for c in range(CTX):
        attempts=np.zeros(4,dtype=int);available=attempts.copy();compar=attempts.copy();agree=attempts.copy()
        pairs=disagree=0
        for s in w.calibration[:nsubjects]:
            for r in range(PRI):
                ref=audit_reference(w,c,int(s),r);obs=[]
                for z in range(4):
                    m=channel.measure(c,int(s),r,z);attempts[z]+=1;obs.append(m)
                    if m.value is not None:
                        available[z]+=1
                        if ref is not None:
                            compar[z]+=1;agree[z]+=int(m.value==ref)
                for i in range(4):
                    for j in range(i+1,4):
                        if obs[i].root!=obs[j].root and obs[i].value is not None and obs[j].value is not None:
                            pairs+=1;disagree+=int(obs[i].value!=obs[j].value)
        a=(available+.5)/(attempts+1);b=(agree+1)/(compar+2)
        rates.append(np.concatenate([a,b,[float((disagree+.5)/(pairs+1)),float(available.sum()/max(1,attempts.sum()))]]))
        rows.append(dict(attempts=attempts.tolist(),available=available.tolist(),comparable=compar.tolist(),
                         agree=agree.tolist(),root_pairs=pairs,root_disagree=disagree))
    return dict(diag=np.stack(rates),rows=rows,requests=channel.requests-before)

def fit_sources(pilots):
    av=np.zeros((CTX,4));at=av.copy();ag=av.copy();co=av.copy()
    for p in pilots:
        for c,r in enumerate(p['rows']):
            av[c]+=r['available'];at[c]+=r['attempts'];ag[c]+=r['agree'];co[c]+=r['comparable']
    return dict(availability=(av+1)/(at+2),agreement=(ag+1)/(co+2),
                counts={'attempts':at.astype(int).tolist(),'available':av.astype(int).tolist(),
                        'comparable':co.astype(int).tolist(),'agree':ag.astype(int).tolist()})

@dataclasses.dataclass
class Proposal:
    answer:int|None
    status:str
    changed:bool
    used_measurements:int
    complete_evidence:bool
    requests:tuple
    measurements:tuple
    plan_geometry_calls:int
    source_metadata_reads:int
    elapsed_ns:int

def prior_slots(w,q,baseline):
    old={};meta=0
    for r,refs in zip(q.roles,baseline.cert):
        fs=[w.source[sid]for sid in refs];meta+=len(fs)
        old[q.context,fs[0].subject,r]=(fs[-1].obj,tuple(refs))
    return old,meta

def resolve_slot(key,old,ledger,quality):
    prior=old.get(key);obs=ledger.get(key,())
    # Unique roots; repeated IDs and same-root duplicates are not new votes.
    grouped={}
    for m in obs:
        if m.value is None:continue
        grouped.setdefault(m.root,{}).setdefault(m.value,[]).append(m.source)
    votes={}
    for root,vs in grouped.items():
        if len(vs)!=1:continue # same-root inconsistency, not independent support
        val,src=next(iter(vs.items()))
        count,weight=votes.get(val,(0,0.))
        votes[val]=(count+1,weight+max(float(quality[key[0],z])for z in src))
    ranked=sorted(votes,key=lambda v:(-votes[v][0],-votes[v][1],v))
    top=ranked[0]if ranked else None
    unique=top is not None and (len(ranked)==1 or votes[top][0]>votes[ranked[1]][0])
    count=votes[top][0]if top is not None else 0
    weight=votes[top][1]if top is not None else 0.
    if prior is not None:
        val=prior[0];changed=unique and top!=val and count>=2
        pending=any(v!=val for v in votes) and not changed
        if changed:return top,True,True,pending,count,len(grouped)
        return val,True,bool(val in votes),pending,votes.get(val,(0,0.))[0],len(grouped)
    pending=len(votes)>1 and not(unique and count>=2)
    if unique and (count>=2 or (len(votes)==1 and count==1 and weight>=.70)):
        return top,True,True,pending,count,len(grouped)
    return None,False,False,pending,count,len(grouped)

def guess(w,c,s,r):
    p=np.rint(w.prediction(Query(s,c,(r,)))).astype(int)%w.side
    return int(p[0]*w.side+p[1])

def path_state(w,q,old,ledger,quality):
    state=[];s=q.start;geocalls=0
    for i,r in enumerate(q.roles):
        key=(q.context,s,r)
        val,evidenced,used,pending,support,seen=resolve_slot(key,old,ledger,quality)
        if val is None:val=guess(w,q.context,s,r);geocalls+=1
        step=dict(index=i,key=key,subject=s,value=val,evidenced=evidenced,used=used,
                  pending=pending,support=support,seen=seen,prior=key in old)
        state.append(step);s=val
    return state,s,geocalls

def source_rank(c,key,ledger,sources,diverse=True):
    seen={m.root for m in ledger.get(key,()) if m.value is not None}
    used={m.source for m in ledger.get(key,())}
    return sorted(range(4),key=lambda z:(
        bool(ROOTS[z]in seen)if diverse else False,
        z in used if diverse else False,
        -float(sources['availability'][c,z]*sources['agreement'][c,z]),z))

def choose_action(mode,w,q,state,ledger,sources,round_index,initial_token=None):
    if mode=='repeat_same' and initial_token is not None:return initial_token
    if mode in ('static_confidence','repeat_same'):
        unresolved=next((x for x in state if not x['evidenced']),None)
        step=unresolved or state[-1]
    elif mode=='active':
        first_unknown=next((x['index']for x in state if not x['evidenced']),len(state))
        def priority(x):
            i=x['index'];c,_,r=x['key']
            # Acquire earliest missing causal step; a later guessed subject may
            # be invalid. A disputed old step earns corroboration. For a fully
            # known path prioritize low observed geometry coherence/late repair.
            if i>first_unknown:return (-10.,-i)
            if x['pending']:return (5.+(i/(len(state)+1)),i)
            if not x['evidenced']:return (6.,-i)
            available_roots=len({ROOTS[z]for z in range(4)}-{
                m.root for m in ledger.get(x['key'],())if m.value is not None})
            if available_roots==0:return (-1.,i)
            risk=1-float(w.coherence[c,r])*float(w.coverage[c,r])
            # Late correction avoids invalidating many downstream slots.
            val=(risk+.35)/(len(state)-i)
            if x['support']>=2:val*=.1
            elif x['support']==1:val*=.35
            if x['used'] and not x['prior']:val*=.4
            return (val,i)
        step=max(state,key=priority)
    else:raise ValueError(mode)
    c=step['key'][0];src=source_rank(c,step['key'],ledger,sources,diverse=mode!='repeat_same')[0]
    return int(step['index']),int(src)

def acquire(w,q,baseline,channel,sources,mode,tokens=None):
    t=time.perf_counter_ns();quality=sources['agreement'];old,meta=prior_slots(w,q,baseline)
    ledger={};req=[];obs=[];geocalls=0;initial_token=None
    for i in range(K):
        state,end,g=path_state(w,q,old,ledger,quality);geocalls+=g
        token=tuple(tokens[i])if tokens is not None else choose_action(mode,w,q,state,ledger,sources,i,initial_token)
        if initial_token is None:initial_token=token
        j,src=token;assert 0<=j<len(q.roles) and 0<=src<4
        key=state[j]['key'];m=channel.measure(*key,src)
        assert (m.context,m.subject,m.role)==key
        ledger.setdefault(key,[]).append(m);req.append((j,src));obs.append(m)
    state,end,g=path_state(w,q,old,ledger,quality);geocalls+=g
    complete=all(x['evidenced']for x in state);used=sum(x['used']for x in state)
    changed=bool(complete and used and end!=baseline.answer)
    # No new evidence, incomplete path, or unsupported change -> unchanged.
    answer=end if changed else baseline.answer
    status='proposal_update'if changed else ('unresolved_proposal'if not complete else'based_unchanged')
    return Proposal(answer,status,changed,used,complete,tuple(req),tuple(obs),geocalls,meta,time.perf_counter_ns()-t)

def untouched(baseline,status='protected'):
    return Proposal(baseline.answer,status,False,0,False,(),(),0,0,0)

def quota_tokens(queries,eligible,active,seed,rep):
    """Exact (step,source) quota per context/depth/round, independent of labels."""
    rng=np.random.default_rng(seed+7919*rep+913_571)
    rows=[list(p.requests) for p in active]
    groups={}
    for i,q in enumerate(queries):
        if eligible[i]:groups.setdefault((q.context,len(q.roles)),[]).append(i)
    for indices in groups.values():
        for j in range(K):
            source=[active[i].requests[j]for i in indices]
            perms=rng.permutation(len(indices))
            for i,k in zip(indices,perms,strict=True):rows[i][j]=source[int(k)]
    return [tuple(x)for x in rows]

def truth_endpoint(gold,q):
    s=q.start
    for r in q.roles:s=int(gold[q.context,r,s])
    return s

def score(w,qs,base,rows,gold,eligible,simple,old):
    out={}
    def add(k,v):out[k]=out.get(k,0)+v
    for i,(q,b,p) in enumerate(zip(qs,base,rows,strict=True)):
        target=truth_endpoint(gold,q);before=b.answer==target;after=p.answer==target
        e=bool(eligible[i]);group='admitted'if e else'protected'
        for k,v in (('queries',1),('correct',int(after)),('base_correct',int(before)),
          ('changed',int(p.changed)),('wrong_to_right',int(not before and after)),
          ('right_to_wrong',int(before and not after)),('wrong_update',int(p.changed and not after)),
          ('correct_update',int(p.changed and after)),('abstain',int(p.answer is None)),
          ('proposal_update',int(p.status=='proposal_update')),('unresolved_proposal',int(p.status=='unresolved_proposal')),
          ('measurement_used_steps',p.used_measurements),('requests',len(p.requests)),
          ('measurement_values',sum(m.value is not None for m in p.measurements)),
          ('measurement_absent',sum(m.value is None for m in p.measurements)),
          ('unique_observation_ids',len({m.observation_id for m in p.measurements})),
          ('distinct_slot_roots',len({(m.context,m.subject,m.role,m.root)for m in p.measurements if m.value is not None})),
          ('repeated_observation_ids',len(p.measurements)-len({m.observation_id for m in p.measurements})),
          ('planning_geometry_calls',p.plan_geometry_calls),('source_metadata_reads',p.source_metadata_reads),
          ('base_probes',b.work.probes),('base_edge_reads',b.work.edge_reads),('base_geo_reads',b.work.geo_reads),
          ('base_empty_reads',b.work.empty_reads),('base_index_lookups',b.work.index_lookups),
          ('elapsed_ns',p.elapsed_ns),('base_elapsed_ns',b.work.elapsed_ns),
          ('base_false_proof',int(b.kind=='proof'and not before)),
          ('remaining_false_proof',int(not p.changed and b.kind=='proof'and not after)),
          (group+'_queries',1),(group+'_correct',int(after)),(group+'_base_correct',int(before)),
          ('simple_queries',int(simple[i])),('simple_exact',int(simple[i]and p.answer==b.answer and not p.requests)),
          ('old_queries',int(old[i])),('old_exact',int(old[i]and p.answer==b.answer and not p.requests))):
            add(k,v)
    assert out['requests']==K*int(np.sum(eligible)) or all(not p.requests for p in rows)
    return out

def action_signature(rows):
    return hashlib.sha256(repr(tuple((p.requests,p.answer,p.status)for p in rows)).encode()).hexdigest()

def observation_signature(rows):
    return hashlib.sha256(repr(tuple(tuple(dataclasses.astuple(m)for m in p.measurements)for p in rows)).encode()).hexdigest()

def scenario(w,current,qs,base,graph_guard,source_guard,sources,shared=False,channel_ood=False):
    view=ObservationWorld(w);pilot_channel=Channel(w,current,shared,channel_ood);p=pilot(view,MeasurementPort(pilot_channel))
    gd=ood_score(graph_guard,context_diagnostics(view));sd=ood_score(source_guard,p['diag'])
    ok=(gd<=graph_guard['threshold'])&(sd<=source_guard['threshold'])
    simple=np.asarray([len(q.roles)==1 for q in qs]);old=np.arange(len(qs))%5==0
    eligible=(~simple)&(~old)&np.asarray([ok[q.context]for q in qs])
    rows={'fixed_refine16':[untouched(b,'fixed')for b in base]};counts={};channels={}
    for mode in ('active','static_confidence','repeat_same'):
        ch=Channel(w,current,shared,channel_ood);port=MeasurementPort(ch)
        arr=[acquire(view,q,b,port,sources,mode)if eligible[i]else untouched(b)for i,(q,b)in enumerate(zip(qs,base,strict=True))]
        assert ch.requests==int(eligible.sum())*K
        rows[mode]=arr;counts[mode]=ch.requests
    active=rows['active']
    for rep in range(4):
        tokens=quota_tokens(qs,eligible,active,w.seed,rep)
        ch=Channel(w,current,shared,channel_ood);port=MeasurementPort(ch)
        arr=[acquire(view,q,b,port,sources,'replay',tokens[i])if eligible[i]else untouched(b)
             for i,(q,b)in enumerate(zip(qs,base,strict=True))]
        # Exact token quota per round/context/depth, not merely total requests.
        def quota(a):
            from collections import Counter
            return Counter((qs[i].context,len(qs[i].roles),j,*t)for i,x in enumerate(a)for j,t in enumerate(x.requests))
        assert quota(arr)==quota(active)
        rows[f'quota_random_{rep}']=arr;counts[f'quota_random_{rep}']=ch.requests
    ch=Channel(w,current,shared,channel_ood,null=True);port=MeasurementPort(ch)
    arr=[acquire(view,q,b,port,sources,'replay',active[i].requests)if eligible[i]else untouched(b)
         for i,(q,b)in enumerate(zip(qs,base,strict=True))]
    assert all(a.answer==b.answer and not a.changed for a,b in zip(arr,base,strict=True))
    rows['null_replay']=arr;counts['null_replay']=ch.requests
    for name,arr in rows.items():
        for i,(b,r)in enumerate(zip(base,arr,strict=True)):
            if not eligible[i]:assert r.answer==b.answer and not r.requests and not r.changed
    # Freeze all outputs before scoring against latent current truth.
    result=dict(graph_ood=gd.tolist(),channel_ood=sd.tolist(),graph_accepted=int((gd<=graph_guard['threshold']).sum()),
                source_accepted=int((sd<=source_guard['threshold']).sum()),accepted_contexts=int(ok.sum()),
                eligible_queries=int(eligible.sum()),old_queries=int(old.sum()),simple_queries=int(simple.sum()),
                pilot_requests=p['requests'],pilot=p['rows'],action_hashes={k:action_signature(v)for k,v in rows.items()},
                observation_hashes={k:observation_signature(v)for k,v in rows.items()},
                request_counts=counts,policies={k:score(w,qs,base,v,current,eligible,simple,old)for k,v in rows.items()},
                per_query=dict(eligible=eligible.astype(int).tolist(),
                    base_correct=[int(b.answer==truth_endpoint(current,q))for q,b in zip(qs,base)],
                    policy_correct={k:[int(a.answer==truth_endpoint(current,q))for q,a in zip(qs,v)]for k,v in rows.items()},
                    policy_changed={k:[int(a.changed)for a in v]for k,v in rows.items()}))
    return result

def pool(per):
    names=next(iter(per.values()))['policies'].keys();out={}
    for n in names:
        z={}
        for p in per.values():
            for k,v in p['policies'][n].items():z[k]=z.get(k,0)+v
        z['accuracy']=z['correct']/z['queries'];z['base_accuracy']=z['base_correct']/z['queries']
        z['admitted_accuracy']=z.get('admitted_correct',0)/max(1,z.get('admitted_queries',0))
        z['mean_acq_us']=z['elapsed_ns']/z['queries']/1e3
        out[n]=z
    return out

def contrasts(per):
    out={};rng=np.random.default_rng(2027010237)
    for name in ('active','static_confidence','repeat_same'):
        for internal in ('fixed_refine16','null_replay','quota_mean','static_confidence','repeat_same'):
            if name==internal:continue
            ds=[]
            for w in per.values():
                p=w['policies'];v=p[name]['correct']/p[name]['queries']
                b=np.mean([r['correct']/r['queries']for k,r in p.items()if k.startswith('quota_random_')])if internal=='quota_mean'else p[internal]['correct']/p[internal]['queries']
                ds.append(v-b)
            a=np.asarray(ds);boot=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
            out[name+'_minus_'+internal]=dict(mean_delta=float(a.mean()),wins=int((a>1e-10).sum()),ties=int((np.abs(a)<=1e-10).sum()),
              worlds=len(a),bootstrap_world_95ci=np.quantile(boot,[.025,.975]).tolist(),per_world_delta=a.tolist())
    return out

def paired_channel_intersection(independent,shared):
    """Same queries and same latent labels, observed-admission intersection."""
    totals={'queries':0,'worlds':len(independent),'independent_correct':0,'shared_correct':0,
            'base_correct':0,'requests_per_arm':0}
    diffs=[]
    for seed_,a in independent.items():
        b=shared[seed_];x=a['per_query'];y=b['per_query']
        assert x['base_correct']==y['base_correct']
        mask=np.asarray(x['eligible'],bool)&np.asarray(y['eligible'],bool)
        n=int(mask.sum());ic=int(np.sum(np.asarray(x['policy_correct']['active'])[mask]))
        sc=int(np.sum(np.asarray(y['policy_correct']['active'])[mask]))
        bc=int(np.sum(np.asarray(x['base_correct'])[mask]));totals['queries']+=n
        totals['independent_correct']+=ic;totals['shared_correct']+=sc;totals['base_correct']+=bc
        totals['requests_per_arm']+=n*K
        if n:diffs.append((ic-sc)/n)
    for k in ('independent','shared','base'):
        totals[k+'_accuracy']=totals[k+'_correct']/max(1,totals['queries'])
    totals['mean_world_independent_minus_shared']=float(np.mean(diffs))if diffs else None
    return totals

def margin_audit(w,current):
    """Evaluation-only fixed slot/source panel: verify modeled marginal rates."""
    a=Channel(w,current,False,False);b=Channel(w,current,True,False)
    counts=[]
    rng=np.random.default_rng(w.seed+29971)
    slots=[(int(rng.integers(CTX)),int(rng.integers(w.n)),int(rng.integers(PRI)))for _ in range(512)]
    for src in range(4):
        av=ea=eb=0;paired_error=0
        for c,s,r in slots:
            x=a.measure(c,s,r,src);y=b.measure(c,s,r,src)
            assert (x.value is None)==(y.value is None)
            if x.value is None:continue
            av+=1;target=int(current[c,r,s]);u=x.value!=target;v=y.value!=target
            ea+=int(u);eb+=int(v);paired_error+=int(u and v)
        counts.append(dict(source=src,attempts=len(slots),available=av,independent_errors=ea,shared_errors=eb,both_errors=paired_error))
    return counts

def clean(o):
    if isinstance(o,dict):return {k:clean(v)for k,v in o.items()if k not in ('elapsed_ns','base_elapsed_ns','mean_acq_us','elapsed_seconds','sha256')}
    if isinstance(o,list):return [clean(v)for v in o]
    return o

def campaign(side=20,dim=64,qcount=384,nfit=12,nheld=12,ndrift=12,seed=2027010237):
    t=time.perf_counter();ss=np.random.SeedSequence(seed).generate_state(nfit+nheld+ndrift)
    sets=[list(map(int,ss[:nfit])),list(map(int,ss[nfit:nfit+nheld])),list(map(int,ss[nfit+nheld:]))]
    fit_graph=[];fit_pilot=[]
    for s in sets[0]:
        w=World(s,side,dim,False);view=ObservationWorld(w);fit_graph.append({'diag':context_diagnostics(view)})
        # Only external channel generator obtains latent truth; pilot/fit do not.
        fit_pilot.append(pilot(view,MeasurementPort(Channel(w,w.gold))))
    sources=fit_sources(fit_pilot);graph_guard=ood_fit(fit_graph);source_guard=ood_fit(fit_pilot)
    names=('current_independent','current_shared','stale_independent','stale_shared','channel_ood','overt_graph_drift')
    outputs={k:{}for k in names};margin=[];immutability=[]
    for s in sets[1]:
        w=World(s,side,dim,False);before=obs_digest(w);qs=w.queries(qcount);view=ObservationWorld(w);base=[run_observed(view,q,16)for q in qs]
        stale,_=shifted_truth(w,'hidden_correlated');margin.append(margin_audit(w,stale))
        for label,current,shared,ood in (('current_independent',w.gold,False,False),('current_shared',w.gold,True,False),
           ('stale_independent',stale,False,False),('stale_shared',stale,True,False),('channel_ood',stale,False,True)):
            outputs[label][str(s)]=scenario(w,current,qs,base,graph_guard,source_guard,sources,shared,ood)
        assert obs_digest(w)==before;immutability.append(before)
    for s in sets[2]:
        w=World(s,side,dim,True);before=obs_digest(w);qs=w.queries(qcount);view=ObservationWorld(w);base=[run_observed(view,q,16)for q in qs]
        outputs['overt_graph_drift'][str(s)]=scenario(w,w.gold,qs,base,graph_guard,source_guard,sources)
        assert obs_digest(w)==before;immutability.append(before)
    result=dict(scope='detached simulated external acquisition; proposal only, no graph mutation',
        params=dict(side=side,entities=side*side,dim=dim,queries_per_world=qcount,nfit=nfit,nheld=nheld,ndrift=ndrift,seed=seed,request_budget=K),
        seeds=dict(zip(('fit','held','drift'),sets)),fit=dict(source_rates={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in sources.items()},
            graph_threshold=graph_guard['threshold'],source_threshold=source_guard['threshold'],pilot_requests=sum(p['requests']for p in fit_pilot)))
    for label,per in outputs.items():
        p=pool(per);counts={}
        for w in per.values():
            for k in ('graph_accepted','source_accepted','accepted_contexts','eligible_queries','pilot_requests','simple_queries','old_queries'):
                counts[k]=counts.get(k,0)+w[k]
        result[label]=dict(worlds=per,pooled=p,counts=counts,paired_contrasts=contrasts(per),
            quota_mean_accuracy=float(np.mean([v['accuracy']for k,v in p.items()if k.startswith('quota_random_')])))
    result['paired_channel_intersection']={k:paired_channel_intersection(outputs[k+'_independent'],outputs[k+'_shared'])for k in ('current','stale')}
    result['margin_audit']=margin
    result['immutable_graph_digests']=immutability
    result['elapsed_seconds']=time.perf_counter()-t
    result['sha256']=hashlib.sha256(json.dumps(clean(result),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--side',type=int,default=20);a.add_argument('--dim',type=int,default=64);a.add_argument('--queries',type=int,default=384)
    a.add_argument('--fit-worlds',type=int,default=12);a.add_argument('--held-worlds',type=int,default=12);a.add_argument('--drift-worlds',type=int,default=12)
    a.add_argument('--seed',type=int,default=2027010237);a.add_argument('--out',type=Path,default=Path('confirm.json'));z=a.parse_args()
    r=campaign(z.side,z.dim,z.queries,z.fit_worlds,z.held_worlds,z.drift_worlds,z.seed)
    z.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print('FIT ',r['fit'])
    for name in ('current_independent','current_shared','stale_independent','stale_shared','channel_ood','overt_graph_drift'):
        print(name,r[name]['counts'])
        for k,p in r[name]['pooled'].items():
            if k.startswith('quota_random_'):continue
            print(k,'acc',round(p['accuracy'],6),'adm',round(p['admitted_accuracy'],6),
                  'wrong->right',p['wrong_to_right'],'right->wrong',p['right_to_wrong'],
                  'changed',p['changed'],'requests',p['requests'],'absent',p['measurement_absent'])
        print('quota_mean',r[name]['quota_mean_accuracy'])
    print('sha256',r['sha256'],'elapsed',r['elapsed_seconds'])
if __name__=='__main__':main()
