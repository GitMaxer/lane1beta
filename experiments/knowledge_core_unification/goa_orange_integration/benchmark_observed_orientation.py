"""G21 observed future-effect distances from real HAPT participants.
Not causal interventions, not HKB qualification, not native semantics.
No future measurements enter input, FIT or CAL participants never enter HELD.
"""
from pathlib import Path
from itertools import combinations
from time import perf_counter
from statistics import median
import argparse,json
import numpy as np
from ..orange_morphogenesis.hapt_observed_transitions import load,PHRASES,HAPT_SHA
from ..goa_orange_geometry.geometry import ProductChart,ContextMetric,EffectBatch,assert_independent_batches
from ..goa_orange_geometry.learned_orientation import fit_basis,OrientedMetric

def features(event):
    a=event['before'][-16:];b=event['motion'][:16]
    if len(b)!=16:raise ValueError('fixed early window required')
    return np.r_[a.mean(0),b.mean(0),b.std(0),b[-4:].mean(0)-b[:4].mean(0)]

def future(event):
    return event['after'][:32].mean(0)

def split_batches(events,people,omitted,version):
    ks=tuple(PHRASES)
    rows=[[(int(u),k)for u in part for k in ks if i==2 or k!=omitted]for i,part in enumerate(people)]
    xf=np.stack([features(events[k])for k in rows[0]])
    yf=np.stack([future(events[k])for k in rows[0]])
    center=xf.mean(0);scale=np.maximum(xf.std(0),1e-8);yscale=np.maximum(yf.std(0),1e-8)
    def batch(part,i):
        l=[];r=[];c=[];v=[];ids=[];groups=[]
        for u in sorted(set(k[0]for k in part)):
            keys=[k for k in part if k[0]==u]
            for a,b in combinations(keys,2):
                x,y=(features(events[k])-center for k in (a,b));d=(future(events[a])-future(events[b]))/yscale
                for j in range(2):
                    l.append(x/scale);r.append(y/scale);c.append(np.eye(2)[j]);v.append(float(np.sum(d[j*3:(j+1)*3]**2)))
                    ids.append(f'{events[a]["source"]}|{events[b]["source"]}|effect{j}');groups.append(f'participant{u}')
        return EffectBatch(np.asarray(l),np.asarray(r),np.asarray(c),np.asarray(v),tuple(ids),tuple(groups),version)
    a,b,c=(batch(p,i)for i,p in enumerate(rows));assert_independent_batches(a,b,c)
    return a,b,c

class PSD:
    def __init__(self,a,ridge):
        d=a.left-a.right;self.mats=[]
        for j in range(2):
            ix=a.context[:,j]==1;x=d[ix];y=a.effect_squared[ix];w=np.sqrt(a.group_weights()[ix])
            K=(x@x.T)**2*w[:,None]*w[None,:]
            K.flat[::len(K)+1]+=max(1e-12,ridge*np.mean(np.diag(K)))
            coef=np.linalg.solve(K,w*y)*w;mat=x.T@(coef[:,None]*x);e,u=np.linalg.eigh((mat+mat.T)/2)
            self.mats.append((u*np.maximum(e,0))@u.T)
        self.mats=np.asarray(self.mats)
    @property
    def numeric_nbytes(self):return self.mats.nbytes
    def predict(self,b):
        d=b.left-b.right;return np.sum(b.context*np.einsum('ni,kij,nj->nk',d,self.mats,d),axis=1)

class Constant:
    def __init__(self,a):
        self.val=np.array([np.average(a.effect_squared[a.context[:,j]==1],weights=a.group_weights()[a.context[:,j]==1])for j in range(2)])
    @property
    def numeric_nbytes(self):return self.val.nbytes
    def predict(self,b):return b.context@self.val

def run(path):
    events,users=load(path);rows=[]
    for seed,omitted in zip((4253,4271,4283,4297,4327,4339),PHRASES):
        p=np.random.default_rng(seed).permutation(users);a,b,c=split_batches(events,(p[:12],p[12:19],p[19:]),omitted,f'hapt-{HAPT_SHA}-{seed}')
        models={};errors={}
        def add(name,factory):
            t=perf_counter();model=factory();fit_ms=1000*(perf_counter()-t)
            predict=model.predict if hasattr(model,'predict')else lambda batch:model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
            def score(batch):
                t=perf_counter();pred=predict(batch);ms=1000*(perf_counter()-t);w=batch.group_weights();err=(pred-batch.effect_squared)**2
                return float(np.sqrt(np.average(err,weights=w))),ms,tuple(float(np.sqrt(np.average(err[batch.context[:,j]==1],weights=w[batch.context[:,j]==1])))for j in range(2))
            models[name]=(model,score,fit_ms);errors[name]=score(b)[0]
        add('mean',lambda:Constant(a));add('euclid',lambda:ContextMetric.fit(ProductChart((24,),(0.,)),a));add('diagonal',lambda:ContextMetric.fit(ProductChart((1,)*24,(0.,)*24),a))
        for ridge in (.05,.2,1.):
            add(f'full_psd_{ridge}',lambda ridge=ridge:PSD(a,ridge))
        for rank in (2,4):
            for method in ('random','pca','effect','effect_shuffled'):
                try:add(f'{method}_{rank}',lambda rank=rank,method=method:OrientedMetric.fit(fit_basis(a,rank,method,seed=seed),a))
                except (ValueError,np.linalg.LinAlgError,RuntimeError) as e:errors[f'{method}_{rank}']=None
        # CAL-selected only; compact effect must beat same/less parameter
        # strongest control. Dense PSD reported separately as upper-budget control.
        compact=[n for n in models if not n.startswith('full_psd')];control=min((n for n in compact if not n.startswith('effect_') or n.startswith('effect_shuffled')),key=lambda n:errors[n]);effect=min((n for n in compact if n.startswith('effect_')and not n.startswith('effect_shuffled')),key=lambda n:errors[n],default=None)
        selected=effect if effect and errors[effect]<.98*errors[control] else control
        dense=min((n for n in models if n.startswith('full_psd')),key=lambda n:errors[n])
        result={}
        for name,(m,score,fit_ms)in models.items():
            hr,hms,parts=score(c);result[name]=dict(cal_rmse=errors[name],held_rmse=hr,held_context_rmse=parts,numeric_bytes=m.numeric_nbytes,fit_ms=fit_ms,held_ms=hms)
        rows.append(dict(seed=seed,omitted_activity=omitted,fit_people=list(map(int,p[:12])),cal_people=list(map(int,p[12:19])),held_people=list(map(int,p[19:])),fit_pairs=len(a.left),cal_pairs=len(b.left),held_pairs=len(c.left),control=control,selected=selected,dense=dense,models=result))
    return dict(caveat='Real HAPT physical observational pair distances, not randomized cause or language; inputs first 16 motion samples and previous 16; effects next 32 after observed transition end; FIT/CAL omit activity, HELD all; groups participants, repeated pairs not independent. Same 24D and same rank controls, full PSD larger memory. CAL selection frozen before held scoring.',source='https://doi.org/10.24432/C54G7M',source_sha=HAPT_SHA,summary=dict(panels=len(rows),promotions=sum(r['selected']!=r['control']for r in rows),selected_held=median(r['models'][r['selected']]['held_rmse']for r in rows),control_held=median(r['models'][r['control']]['held_rmse']for r in rows),dense_held=median(r['models'][r['dense']]['held_rmse']for r in rows)),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
