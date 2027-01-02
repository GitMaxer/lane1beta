"""G22 independently held WISDM coarse cross-device effect orientation.

No aligned device clocks or causal interpretation. Each source group is
one public participant, paired by annotated activity only.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
from itertools import combinations
from statistics import median
import numpy as np
from ..goa_orange.wisdm_interspace import WISDM_SHA,WISDM_OUTER_SHA,VERSION,extract
from ..goa_orange_geometry.geometry import ProductChart,ContextMetric,EffectBatch,assert_independent_batches
from ..goa_orange_geometry.learned_orientation import fit_basis,OrientedMetric
from .benchmark_observed_orientation import PSD,Constant

# First four inertial features + acceleration time shape; last four gyro
# features + gyro time shape. Both independently observed watch contexts.
AXES=((0,1,2,3,8,9),(4,5,6,7,10,11))

def pairs(rows,people,omitted,seed,source='phone',target='watch'):
    if source==target:raise ValueError('distinct observed devices')
    data={(r['person'],r['activity']):r for r in rows}
    keys=[[(u,a)for u in part for a in sorted(set(k[1]for k in data if k[0]==u))if i==2 or a!=omitted]for i,part in enumerate(people)]
    descriptor=lambda k,dev:np.asarray(data[k][dev+'_invariant']).mean(0)
    X=np.stack([descriptor(k,source)for k in keys[0]]);Y=np.stack([descriptor(k,target)for k in keys[0]])
    scale=np.maximum(X.std(0),1e-8);center=X.mean(0);ys=np.maximum(Y.std(0),1e-8)
    def batch(part,i):
        l=[];r=[];c=[];v=[];ids=[];groups=[]
        for u in sorted(set(k[0]for k in part)):
            allpairs=list(combinations([k for k in part if k[0]==u],2))
            # Predeclared budget all arms share; held full inventory.
            if i<2 and len(allpairs)>24:
                choice=np.random.default_rng(seed+int(u)*1009+i).choice(len(allpairs),24,replace=False)
                allpairs=[allpairs[j]for j in sorted(choice)]
            for a,b in allpairs:
                d=(descriptor(a,target)-descriptor(b,target))/ys
                for j,axis in enumerate(AXES):
                    l.append((descriptor(a,source)-center)/scale);r.append((descriptor(b,source)-center)/scale);c.append(np.eye(2)[j]);v.append(float(np.sum(d[list(axis)]**2)))
                    ids.append(f'{source}:{target}:{u}:{a[1]}:{b[1]}:{j}');groups.append(f'participant{u}')
        return EffectBatch(np.asarray(l),np.asarray(r),np.asarray(c),np.asarray(v),tuple(ids),tuple(groups),f'{WISDM_SHA}:{seed}:{source}:{target}')
    a,b,c=(batch(p,i)for i,p in enumerate(keys));assert_independent_batches(a,b,c);return a,b,c

def run(data):
    if (data['version'],data['inner_sha'],data['outer_sha'])!=(VERSION,WISDM_SHA,WISDM_OUTER_SHA):raise ValueError('wrong official source pins')
    records=data['rows'];people=sorted({r['person']for r in records});rows=[]
    for seed,omitted in zip((4421,4441,4457,4481,4507,4519),('A','D','G','J','M','S')):
        p=np.random.default_rng(seed).permutation(people)
        for source,target in (('phone','watch'),('watch','phone')):
            a,b,c=pairs(records,(p[:24],p[24:36],p[36:]),omitted,seed,source,target)
            models={};errors={}
            def add(name,factory):
                model=factory()
                predict=model.predict if hasattr(model,'predict')else lambda batch:model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
                def score(batch):
                    pred=predict(batch);w=batch.group_weights();err=(pred-batch.effect_squared)**2
                    return float(np.sqrt(np.average(err,weights=w))),tuple(float(np.sqrt(np.average(err[batch.context[:,j]==1],weights=w[batch.context[:,j]==1])))for j in range(2))
                models[name]=(model,score);errors[name]=score(b)[0]
            add('mean',lambda:Constant(a));add('euclid',lambda:ContextMetric.fit(ProductChart((12,),(0.,)),a));add('diagonal',lambda:ContextMetric.fit(ProductChart((1,)*12,(0.,)*12),a))
            for ridge in (.05,.2,1.):add(f'full_psd_{ridge}',lambda ridge=ridge:PSD(a,ridge))
            for rank in (2,4):
                for method in ('random','pca','effect','effect_shuffled'):
                    try:add(f'{method}_{rank}',lambda rank=rank,method=method:OrientedMetric.fit(fit_basis(a,rank,method,seed=seed),a))
                    except (ValueError,np.linalg.LinAlgError,RuntimeError):errors[f'{method}_{rank}']=None
            compact=[n for n in models if not n.startswith('full_psd')];control=min((n for n in compact if not n.startswith('effect_')or n.startswith('effect_shuffled')),key=lambda n:errors[n]);effect=min((n for n in compact if n.startswith('effect_')and not n.startswith('effect_shuffled')),key=lambda n:errors[n],default=None)
            selected=effect if effect and errors[effect]<.98*errors[control]else control
            dense=min((n for n in models if n.startswith('full_psd')),key=lambda n:errors[n])
            result={}
            for name,(m,score)in models.items():
                hr,parts=score(c);result[name]=dict(cal_rmse=errors[name],held_rmse=hr,held_context_rmse=parts,numeric_bytes=m.numeric_nbytes)
            rows.append(dict(seed=seed,omitted=omitted,source=source,target=target,fit_people=list(map(int,p[:24])),cal_people=list(map(int,p[24:36])),held_people=list(map(int,p[36:])),fit_pairs=len(a.left),cal_pairs=len(b.left),held_pairs=len(c.left),control=control,selected=selected,dense=dense,models=result))
    return dict(caveat='Real WISDM paired participant/activity device-level observations, not synchronized devices, causal intervention, HKB authority or language. 12D fixed observed invariants. FIT24/CAL12/HELD15 participant-disjoint, omitted activity absent FIT/CAL, equal pair budget; repeated device windows not independent. Full PSD larger budget.',source_sha=WISDM_SHA,summary=dict(panels=len(rows),promotions=sum(r['selected']!=r['control']for r in rows),held_wins=sum(r['models'][r['selected']]['held_rmse']<r['models'][r['control']]['held_rmse']for r in rows),selected_held=median(r['models'][r['selected']]['held_rmse']for r in rows),control_held=median(r['models'][r['control']]['held_rmse']for r in rows),dense_held=median(r['models'][r['dense']]['held_rmse']for r in rows)),rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--wisdm',type=Path);g.add_argument('--descriptors',type=Path);a=p.parse_args()
    if a.descriptors:
        raw=a.descriptors.read_bytes()
        if sha256(raw).hexdigest()!='3ee85c653d6b731fb064af9e78f4e5c632aa4bf60f9d24569a3f9af41813fafc':raise ValueError('unexpected descriptor bytes; regenerate from pinned archive')
        data=json.loads(raw)
    else:data=extract(a.wisdm)
    print(json.dumps(run(data),indent=2))
