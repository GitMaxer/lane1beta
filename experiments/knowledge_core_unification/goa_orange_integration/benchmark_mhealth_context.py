"""G30 independent MHEALTH observed task-relative local chart weights.
Body motion accelerometers only; ECG/health measures intentionally excluded.
No clinical interpretation, causal intervention, HKB authority or native claim.
"""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from statistics import median
import argparse,json,zipfile
import numpy as np
from .relative_orientation import RelativeBatch,RelativeMetric

SOURCE_SHA='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'
DEVICES=('chest','ankle','arm')
COLS=(0,1,2,5,6,7,14,15,16,23)
GRID=tuple(np.array([a,b,4-a-b],float)/4 for a in range(5)for b in range(5-a))

def descriptor(x):
    """Fixed 6D per sensor, orientation-specific moments of acceleration."""
    return np.r_[x.mean(0),x.std(0)]

def windows(data):
    if data.ndim!=2 or data.shape[1]!=10 or not np.isfinite(data).all():raise ValueError('finite accelerometers+activity')
    label=data[:,-1];edges=np.r_[0,np.flatnonzero(label[1:]!=label[:-1])+1,len(label)]
    result=[]
    for activity in range(1,13):
        starts=[i for a,b in zip(edges,edges[1:])if label[a]==activity for i in range(a,b-99,100)]
        if len(starts)<4:continue
        # Fixed 4 non-overlapping two-second windows distributed across recording.
        for i in np.asarray(starts)[np.linspace(0,len(starts)-1,4,dtype=int)]:
            x=data[i:i+50,:9].reshape(50,3,3);y=data[i+50:i+100,:9].reshape(50,3,3)
            result.append((activity,int(i),np.stack([descriptor(x[:,j])for j in range(3)]),np.stack([descriptor(y[:,j])for j in range(3)])))
    return result

def load(path):
    path=Path(path);h=sha256()
    with path.open('rb')as f:
        while chunk:=f.read(1<<20):h.update(chunk)
    if h.hexdigest()!=SOURCE_SHA:raise ValueError('official MHEALTH archive hash mismatch')
    rows=[]
    with zipfile.ZipFile(path)as z:
        for actor in range(1,11):
            with z.open(f'MHEALTHDATASET/mHealth_subject{actor}.log')as f:
                # Read only requested motion columns and activity; ECG ignored.
                d=np.loadtxt(f,usecols=COLS)
            rows.extend((actor,*v)for v in windows(d))
    return rows

def split(rows,people,omitted,seed):
    selected=[[r for r in rows if r[0]in group and (j==2 or r[1]!=omitted)]for j,group in enumerate(people)]
    xs=np.maximum(np.stack([r[3]for r in selected[0]]).std(0),1e-8)
    ys=np.maximum(np.stack([r[4]for r in selected[0]]).std(0),1e-8)
    out=[]
    for i,part in enumerate(selected):
        near=[];far=[];ctx=[];groups=[];possible=0
        for actor in sorted(set(r[0]for r in part)):
            p=[r for r in part if r[0]==actor];rng=np.random.default_rng(seed+actor*1009+i)
            # Fixed 128/256 distinct ordered anchor + unordered candidate triples.
            chosen=set();cap=128 if i<2 else 256
            while len(chosen)<min(cap,len(p)*(len(p)-1)*(len(p)-2)//2):
                q,a,b=map(int,rng.choice(len(p),3,replace=False));a,b=sorted((a,b));chosen.add((q,a,b))
            for q,a,b in sorted(chosen):
                qa=(p[q][3]-p[a][3])/xs;qb=(p[q][3]-p[b][3])/xs
                ta=(p[q][4]-p[a][4])/ys;tb=(p[q][4]-p[b][4])/ys
                for j in range(3):
                    possible+=1;da=float(ta[j]@ta[j]);db=float(tb[j]@tb[j])
                    if abs(da-db)<=.05*max(da+db,1e-12):continue
                    n,f=(qa,qb)if da<db else(qb,qa)
                    near.append(n.reshape(-1));far.append(f.reshape(-1));ctx.append(j);groups.append(f'actor{actor}')
        out.append((RelativeBatch(np.asarray(near),np.asarray(far),np.asarray(ctx),tuple(groups),f'{SOURCE_SHA}:{seed}'),possible))
    assert not(set(out[0][0].groups)&set(out[1][0].groups)or set(out[0][0].groups)&set(out[2][0].groups)or set(out[1][0].groups)&set(out[2][0].groups))
    return out

def factor_design(batch):
    n=batch.near.reshape(-1,3,6);f=batch.far.reshape(-1,3,6)
    return np.sum(f*f-n*n,axis=2)/np.maximum(np.sum(n*n+f*f,axis=(1,2))[:,None],1e-12)

def accuracy(margin,batch,take=None):
    if take is None:take=np.ones(len(margin),bool)
    acc=np.where(margin>1e-12,1.,np.where(margin<-1e-12,0.,.5))
    return float(np.average(acc[take],weights=batch.weights[take]))

def grid_shares(batch):
    z=factor_design(batch);out=[]
    for j in range(3):
        m=batch.context==j
        out.append(max(GRID,key=lambda w:(accuracy(z@w,batch,m),-np.count_nonzero(w),tuple(w))))
    return np.asarray(out)

def run(rows):
    results=[]
    for seed,omitted in zip((5413,5431,5449,5471,5501,5507,5521,5557),(1,3,4,6,7,9,10,12)):
        actor=np.random.default_rng(seed).permutation(np.arange(1,11));(a,at),(b,bt),(c,ct)=split(rows,(actor[:5],actor[5:7],actor[7:]),omitted,seed)
        # Models consume same 18D input and same observed target preferences.
        learned=grid_shares(a);models={'uniform':np.ones((3,3))/3,'same_device':np.eye(3),'fit_grid':learned}
        za,zb,zc=map(factor_design,(a,b,c))
        # Strong single-chart per task context selected on FIT, not HELD.
        models['fit_single']=np.stack([max(np.eye(3),key=lambda w:accuracy(za@w,a,a.context==j))for j in range(3)])
        diag=RelativeMetric.fit(a,0,'diagonal')
        def predict(batch,z,m):return np.sum(z*m[batch.context],axis=1)
        cal={n:accuracy(predict(b,zb,m),b)for n,m in models.items()};cal['diagonal']=accuracy(diag.margin(b),b)
        control=max((n for n in cal if n!='fit_grid'),key=lambda n:cal[n]);cm=diag.margin(b)if control=='diagonal'else predict(b,zb,models[control])
        gm=predict(b,zb,learned)
        group_gains=[accuracy(gm,b,np.asarray(b.groups)==g)-accuracy(cm,b,np.asarray(b.groups)==g)for g in sorted(set(b.groups))]
        selected='fit_grid'if cal['fit_grid']>cal[control]+.03 and min(group_gains)>0 else control
        held={n:accuracy(predict(c,zc,m),c)for n,m in models.items()};held['diagonal']=accuracy(diag.margin(c),c)
        results.append(dict(seed=seed,omitted=omitted,fit_people=actor[:5].tolist(),cal_people=actor[5:7].tolist(),held_people=actor[7:].tolist(),fit_triplets=len(a.near),cal_triplets=len(b.near),held_triplets=len(c.near),fit_possible=at,cal_possible=bt,held_possible=ct,selected=selected,control=control,cal_accuracy=cal,held_accuracy=held,group_cal_gains=group_gains,fit_grid=learned.tolist(),fit_grid_mean_active=float(np.mean(np.count_nonzero(learned,axis=1))),grid_bytes=learned.nbytes,diagonal_bytes=diag.numeric_nbytes))
    return dict(caveat='Independent MHEALTH observational synchronized motion channels, nonoverlap first/next second, actor groups 5/2/3 (only two CAL groups; no universal guarantee), entire activity omitted FIT/CAL; 8 repeated split seeds, not independently sampled actors. No ECG/health interpretation, causal or native claim. FIT-only simplex grid, CAL >3pp and both actors positive promotion.',source_sha=SOURCE_SHA,source='https://doi.org/10.24432/C5TW22',summary=dict(source_windows=len(rows),panels=len(results),promotions=sum(r['selected']=='fit_grid'for r in results),held_wins=sum(r['held_accuracy'][r['selected']]>r['held_accuracy'][r['control']]for r in results),median_selected=median(r['held_accuracy'][r['selected']]for r in results),median_control=median(r['held_accuracy'][r['control']]for r in results),held_triplets=sum(r['held_triplets']for r in results),median_active=median(r['fit_grid_mean_active']for r in results)),rows=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args();print(json.dumps(run(load(a.mhealth)),indent=2))
