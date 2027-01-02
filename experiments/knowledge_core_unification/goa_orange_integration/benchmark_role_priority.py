"""G53 grouped fitted read-priority gate; CAL written before HELD."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA,DEVICES
from .benchmark_observed_facet_bounds import simplex
from .benchmark_role_refinement_external import refine
from .role_priority import PriorityModel,fit_models,query_upper,clairvoyant_calls

SEEDS=(5413,5431,5449,5471,5501,5507,5521,5557)
OMITTED=(1,3,4,6,7,9,10,12)
SIMPLE=('widest','fixed_role','fit_mean')
RIDGES=('0.01','0.1','1.0','10.0')
POLICIES=(*SIMPLE,*('ridge'+k for k in RIDGES))

def arrays(records):
    return np.array([r[0]for r in records]),np.array([r[1]for r in records]),np.stack([r[3].ravel()for r in records])

def training(z,actor,activity,people,omitted,seed):
    a=[];b=[];g=[]
    for person in people:
        ids=np.flatnonzero((actor==person)&(activity!=omitted));rng=np.random.default_rng(seed+int(person)*131)
        pairs=set()
        while len(pairs)<128:
            i,j=map(int,rng.choice(ids,2,replace=False));pairs.add((i,j))
        for i,j in sorted(pairs):a.append(z[i]);b.append(z[j]);g.append(int(person))
    return np.asarray(a),np.asarray(b),np.asarray(g)

def model_wire(m):
    return dict(base=m.base,mean=m.mean.tolist(),scale=m.scale.tolist(),coefficient=m.coefficient.tolist())
def model_read(o):
    return PriorityModel(o['base'],np.asarray(o['mean']),np.asarray(o['scale']),np.asarray(o['coefficient']))

def evaluate(z,actor,activity,people,omitted,seed,base,models,ratios,phase):
    rows={}
    for person in people:
        rs={p:dict(calls=0,correct=0,queries=0,ms=0.,oracle_lower=0)for p in POLICIES}
        ids=np.flatnonzero((actor==person)&((activity!=omitted)if phase=='CAL'else True));rng=np.random.default_rng(seed+int(person)*101)
        for _ in range(48):
            qid,*cid=rng.choice(ids,13,replace=False);q=z[qid];x=z[cid]
            oracle=int(np.argmin(np.sum((q-x)**2,axis=(1,2,3))));lower=clairvoyant_calls(q,x,base)
            if lower is None:continue
            for policy in POLICIES:
                start=perf_counter();priority=None
                if policy=='fixed_role':priority=np.broadcast_to(-np.arange(3),(12,3))
                elif policy=='fit_mean':priority=np.broadcast_to(ratios*query_upper(q[None,:,:,:])[0],(12,3))
                elif policy.startswith('ridge'):priority=models[policy[5:]].scores(np.broadcast_to(q,x.shape),x[:,base])
                c,b,_=refine(q,x,base,39,'best_first',priority);ms=(perf_counter()-start)*1000
                assert b==oracle and c>=lower
                d=rs[policy];d['calls']+=c;d['correct']+=int(b==oracle);d['queries']+=1;d['oracle_lower']+=lower;d['ms']+=ms
        rows[int(person)]=rs
    return rows

def aggregate(rows):
    return {p:{k:sum(r[p][k]for r in rows.values())for k in ('calls','correct','queries','ms','oracle_lower')}for p in POLICIES}

def cal(records):
    actor,activity,data=arrays(records);panels=[]
    for seed,omitted in zip(SEEDS,OMITTED):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted);mean=data[F].mean(0);std=np.maximum(data[F].std(0),1e-8)
        z=simplex(data,mean,std).reshape(-1,3,3,3);q,x,g=training(z,actor,activity,p[:5],omitted,seed)
        for base in range(3):
            models,ratios=fit_models(q,x,g,base);rows=evaluate(z,actor,activity,p[5:7],omitted,seed,base,models,ratios,'CAL');s=aggregate(rows)
            control=min(SIMPLE,key=lambda v:(s[v]['calls'],v));candidate=min(('ridge'+k for k in RIDGES),key=lambda v:(s[v]['calls'],v))
            gains=[rows[i][control]['calls']-rows[i][candidate]['calls']for i in rows];gain=1-s[candidate]['calls']/s[control]['calls']
            selected=candidate if gain>.02 and min(gains)>0 else control
            panels.append(dict(seed=seed,omitted=omitted,base=base,fit=p[:5].tolist(),cal=p[5:7].tolist(),held=p[7:].tolist(),mean=mean.tolist(),std=std.tolist(),models={k:model_wire(v)for k,v in models.items()},ratios=ratios.tolist(),model_bytes=next(iter(models.values())).numeric_nbytes,selected=selected,control=control,candidate=candidate,cal_gain=gain,cal_actor_gains=gains,cal_summary=s,cal_actors=rows))
    return dict(source_sha=SOURCE_SHA,source='https://doi.org/10.24432/C5TW22',protocol='G53_PROTOCOL.md',panels=panels)

def held(records,gate):
    if gate['source_sha']!=SOURCE_SHA:raise ValueError('wrong frozen data source')
    actor,activity,data=arrays(records);panels=[]
    for p in gate['panels']:
        z=simplex(data,np.asarray(p['mean']),np.asarray(p['std'])).reshape(-1,3,3,3);models={k:model_read(v)for k,v in p['models'].items()}
        rows=evaluate(z,actor,activity,p['held'],p['omitted'],p['seed'],p['base'],models,np.asarray(p['ratios']),'HELD');s=aggregate(rows)
        panels.append(dict(seed=p['seed'],base=DEVICES[p['base']],held_people=p['held'],selected=p['selected'],control=p['control'],candidate=p['candidate'],cal_gain=p['cal_gain'],held=s,held_actors=rows))
    out={}
    for label in ('all',*DEVICES):
        rr=[p for p in panels if label=='all'or p['base']==label]
        out[label]=dict(panels=len(rr),promotions=sum(p['selected'].startswith('ridge')for p in rr),held_promoted_wins=sum(p['selected'].startswith('ridge')and p['held'][p['selected']]['calls']<p['held'][p['control']]['calls']for p in rr),selected_calls=sum(p['held'][p['selected']]['calls']for p in rr),control_calls=sum(p['held'][p['control']]['calls']for p in rr),hypothetical_model_calls=sum(p['held'][p['candidate']]['calls']for p in rr),**{policy:{k:sum(p['held'][policy][k]for p in rr)for k in ('calls','correct','queries','ms','oracle_lower')}for policy in POLICIES})
    return dict(source_sha=SOURCE_SHA,caveat='Simulated read ordering on actual observed motion descriptors; all exact geometric results, no source provenance on external values, no new facts or semantic outcome. Gate frozen before held. Repeated participants across splits.',summary=out,panels=panels)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--phase',choices=('cal','held'),required=True);p.add_argument('--gate',type=Path);a=p.parse_args();records=load(a.mhealth)
    print(json.dumps(cal(records)if a.phase=='cal'else held(records,json.loads(a.gate.read_text())),indent=2))
