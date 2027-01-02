"""G23 prospective exploratory relative-order metric on real WISDM views."""
from pathlib import Path
from itertools import combinations
from hashlib import sha256
import argparse,json
import numpy as np
from statistics import median
from time import perf_counter
from .benchmark_crossdevice_orientation import AXES,WISDM_SHA,WISDM_OUTER_SHA,VERSION,extract
from .relative_orientation import RelativeBatch,RelativeMetric

def build(rows,people,omitted,seed,source,target):
    data={(r['person'],r['activity']):r for r in rows}
    keys=[[(u,a)for u in part for a in sorted(set(k[1]for k in data if k[0]==u))if i==2 or a!=omitted]for i,part in enumerate(people)]
    descriptor=lambda k,dev:np.asarray(data[k][dev+'_invariant']).mean(0)
    X=np.stack([descriptor(k,source)for k in keys[0]]);Y=np.stack([descriptor(k,target)for k in keys[0]])
    scale=np.maximum(X.std(0),1e-8);ys=np.maximum(Y.std(0),1e-8)
    def batch(part,i):
        near=[];far=[];ctx=[];groups=[];total=0
        for u in sorted(set(k[0]for k in part)):
            keys_u=[k for k in part if k[0]==u]
            xs={k:descriptor(k,source)/scale for k in keys_u};ysu={k:descriptor(k,target)/ys for k in keys_u}
            triples=[(q,a,b)for q in keys_u for a,b in combinations([k for k in keys_u if k!=q],2)]
            cap=96 if i<2 else 256
            if len(triples)>cap:
                choose=np.random.default_rng(seed+int(u)*1009+i).choice(len(triples),cap,replace=False);triples=[triples[j]for j in sorted(choose)]
            for q,a,b in triples:
                for j,axis in enumerate(AXES):
                    total+=1
                    da=float(np.sum((ysu[q][list(axis)]-ysu[a][list(axis)])**2));db=float(np.sum((ysu[q][list(axis)]-ysu[b][list(axis)])**2))
                    # Explicit observed target preference; near ties unknown.
                    if abs(da-db)<=.05*max(da+db,1e-12):continue
                    n,f=(a,b)if da<db else (b,a)
                    near.append(xs[q]-xs[n]);far.append(xs[q]-xs[f]);ctx.append(j);groups.append(f'participant{u}')
        return RelativeBatch(np.asarray(near),np.asarray(far),np.asarray(ctx),tuple(groups),f'{WISDM_SHA}:{seed}:{source}:{target}'),total
    result=[batch(p,i)for i,p in enumerate(keys)]
    assert not(set(result[0][0].groups)&set(result[1][0].groups)or set(result[0][0].groups)&set(result[2][0].groups)or set(result[1][0].groups)&set(result[2][0].groups))
    return result

def run(data):
    if (data['version'],data['inner_sha'],data['outer_sha'])!=(VERSION,WISDM_SHA,WISDM_OUTER_SHA):raise ValueError('source pins')
    records=data['rows'];people=sorted({r['person']for r in records});rows=[]
    for seed,omitted in zip((4621,4637,4651,4663,4679,4691),('B','E','H','K','O','R')):
        p=np.random.default_rng(seed).permutation(people)
        for src,tar in (('phone','watch'),('watch','phone')):
            (a,at),(b,bt),(c,ct)=build(records,(p[:24],p[24:36],p[36:]),omitted,seed,src,tar)
            models={};errors={}
            def add(name,rank,method):
                start=perf_counter();m=RelativeMetric.fit(a,rank,method,seed=seed);fit_ms=1000*(perf_counter()-start)
                def score(batch):
                    start=perf_counter();margin=m.margin(batch);ms=(perf_counter()-start)*1000;w=batch.weights
                    acc=np.where(margin>1e-12,1.,np.where(margin<-1e-12,0.,.5))
                    return float(np.average(acc,weights=w)),ms
                models[name]=(m,score,fit_ms);errors[name]=score(b)[0]
            add('euclid',0,'euclid');add('diagonal',0,'diagonal')
            for rank in (2,4):
                for method in ('random','pca','shuffled','relative'):add(f'{method}_{rank}',rank,method)
            control=max((n for n in models if not n.startswith('relative')),key=lambda n:(errors[n],-models[n][0].numeric_nbytes))
            rel=max((n for n in models if n.startswith('relative')),key=lambda n:(errors[n],-models[n][0].numeric_nbytes))
            selected=rel if errors[rel]>errors[control]+.02 else control
            result={}
            for name,(m,score,fit_ms)in models.items():
                hr,hms=score(c);result[name]=dict(cal_accuracy=errors[name],held_accuracy=hr,bytes=m.numeric_nbytes,fit_ms=fit_ms,held_ms=hms)
            rows.append(dict(seed=seed,omitted_activity=omitted,source=src,target=tar,fit_people=list(map(int,p[:24])),cal_people=list(map(int,p[24:36])),held_people=list(map(int,p[36:])),fit_triplets=len(a.near),cal_triplets=len(b.near),held_triplets=len(c.near),fit_possible=at,cal_possible=bt,held_possible=ct,selected=selected,control=control,models=result))
    return dict(caveat='Exploratory new relative objective after G21/G22 on same public WISDM corpus, new predefined split seeds (participants reused across panels, not external confirmation). Observational device preferences, no causal/semantic or HKB/native claim; 5% relative target ties omitted. Equal feature, triplet, rank budgets, strict actor and omitted activity separation. 2pp CAL promotion gate.',summary=dict(panels=len(rows),promotions=sum(r['selected']!=r['control']for r in rows),held_wins=sum(r['models'][r['selected']]['held_accuracy']>r['models'][r['control']]['held_accuracy']for r in rows),median_selected=median(r['models'][r['selected']]['held_accuracy']for r in rows),median_control=median(r['models'][r['control']]['held_accuracy']for r in rows),held_triplets=sum(r['held_triplets']for r in rows)),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--wisdm',type=Path);g.add_argument('--descriptors',type=Path);a=p.parse_args()
    if a.descriptors:
        raw=a.descriptors.read_bytes()
        if sha256(raw).hexdigest()!='3ee85c653d6b731fb064af9e78f4e5c632aa4bf60f9d24569a3f9af41813fafc':raise ValueError('descriptor bytes')
        data=json.loads(raw)
    else:data=extract(a.wisdm)
    print(json.dumps(run(data),indent=2))
