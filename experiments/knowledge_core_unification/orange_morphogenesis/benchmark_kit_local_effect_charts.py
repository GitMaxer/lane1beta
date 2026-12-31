"""M199 context-local signed M over actual natural captions and measured
first .5s pose. Shared FIT prior frozen; new SUPPORT source contributes to
one anonymous prefix chart. Compare globally updated same-source memory
and local residual; CAL selects gain (including zero). Held motion effect
not used to route. Exact unrelated chart retention after source revoke.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .signed_effect_memory import observe,SignedEffectMemory
from .paired_physical_embedding import kmeans,nearest,mutual_information
from .local_dendritic_intervention import unit
from .intervention_geometry import _pin

def pre(r,parity):
    t=r['time']-r['time'][0];ix=np.flatnonzero(t<.5)[parity::2];a=r['angles'][ix]
    if len(ix)<4:return None
    da=np.arctan2(np.sin(np.diff(a,axis=0)),np.cos(np.diff(a,axis=0)))/np.diff(t[ix])[:,None]
    return np.concatenate((np.sin(a).mean(0),np.cos(a).mean(0),np.tanh(da.mean(0)/4),np.tanh(np.abs(da).mean(0)/4),[r['position'][ix,2].mean()/1000.]))

def run(seed,rs,cache,native_pin):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.4*len(groups));ns=int(.25*len(groups));nc=int(.15*len(groups))
    sets=[set(groups[:nf]),set(groups[nf:nf+ns]),set(groups[nf+ns:nf+ns+nc]),set(groups[nf+ns+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','support','cal','held'),sets)}
    fi,su,ca,he=(split[k] for k in ('fit','support','cal','held'))
    if min(map(len,split.values()))<8:return dict(seed=seed,qualified=False)
    x=np.stack([r['p0'] for r in rs]);y=np.stack([r['p1'] for r in rs]);a=np.concatenate((x[fi],y[fi]));mu=a.mean(0);sd=np.maximum(a.std(0),.05);_,_,vt=np.linalg.svd((a-mu)/sd,full_matrices=False)
    opts=[]
    for d in (4,8,16):
        z=(x-mu)/sd@vt[:d].T;w=(y-mu)/sd@vt[:d].T
        for k in (3,4,6):
            c=kmeans(np.concatenate((z[fi],w[fi])),k,seed+d*31+k)
            f=nearest(np.concatenate((z[fi],w[fi])),c);l=nearest(z[ca],c);r=nearest(w[ca],c)
            if np.min(np.bincount(f,minlength=k))<4 or len(set(l))<2 or len(set(r))<2:continue
            pp=list(rng.permutation(len(ca)));pp=dict(zip(pp,pp[1:]+pp[:1]));mi=mutual_information(l,r,k);null=mutual_information(l,r[[pp[i] for i in range(len(ca))]],k)
            opts.append((mi-null-.02*k,d,k,c,z,w))
    if not opts:return dict(seed=seed,qualified=False)
    _,d,k,c,z,w=max(opts,key=lambda x:x[0])
    def pair(i):
        da=np.sum((c-z[i])**2,axis=1);db=np.sum((c-w[i])**2,axis=1);a,b=np.argmin(da),np.argmin(db);da,db=np.sort(da),np.sort(db)
        return int(a) if a==b else None,float(min((da[1]-da[0])/max(da[1],1e-12),(db[1]-db[0])/max(db[1],1e-12))),float(-max(da[0],db[0]))
    cal={}
    for i in ca:
        q,m,s=pair(i)
        if q is not None:cal.setdefault(q,[]).append((i,m,s))
    gates={q:(float(np.quantile([m for i,m,s in v],.1)),float(np.quantile([s for i,m,s in v],.1))) for q,v in cal.items() if len({rs[i]['group'] for i,m,s in v})>=2}
    def route(i):
        q,m,s=pair(i);g=gates.get(q)
        return q if g is not None and m>=g[0] and s>=g[1] else None
    routes={i:route(i) for i in su+ca+he}
    Y=np.stack([effect(r) for r in rs]);scale=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4]);Y=Y/scale
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    vv=sorted({v for i in fi for q in caps[i] for v in features(q,'context_sparse')});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
    for i in fi:
        for t in {v for q in caps[i] for v in features(q,'context_sparse')}:df[vi[t]]+=1
    idf=np.log((len(fi)+1)/(df+1))+1;H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).choice((-1.,1.),size=512) for t in vv])
    def cue(q,width):
        if width==64:return cache[q]['native64']
        v=np.zeros(len(vi))
        for t in features(q,'context_sparse'):
            if t in vi:v[vi[t]]+=1
        z=(v*idf)@H[:,:width]
        return unit(z) if np.linalg.norm(z)>1e-12 else None
    allm={}
    for width in (64,128,512):
        ep=_pin(('KIT-context-effect',seed,width,native_pin,vv,tuple(map(float,idf)),tuple(map(float,scale))))
        def obs(i,y=None):
            z=[cue(q,width) for q in caps[i]];z=[v for v in z if v is not None]
            return observe(rs[i]['id'],rs[i]['pin'],z,Y[i] if y is None else y,width=width) if z else None
        fit_obs=[o for i in fi if (o:=obs(i)) is not None]
        base=SignedEffectMemory(width,ep,ridge=.2);global_m=SignedEffectMemory(width,ep,ridge=.2)
        for start in range(0,len(fit_obs),64):
            base.transaction(expected=base.pin(),add=fit_obs[start:start+64]);global_m.transaction(expected=global_m.pin(),add=fit_obs[start:start+64])
        def predicted(memory,v):
            r=memory.query(v,expected=memory.pin(),expected_encoder=ep)
            return np.asarray(r.field) if r is not None else np.zeros(3)
        new=[];local={};local_sources={}
        for i in su:
            chart=routes[i]
            if chart is None:continue
            o=obs(i)
            if o is None:continue
            new.append(o)
            residual=Y[i]-np.mean([predicted(base,v) for v in o.cues],axis=0)
            ro=obs(i,residual)
            if chart not in local:local[chart]=SignedEffectMemory(width,ep,ridge=.2);local_sources[chart]=[]
            local[chart].transaction(expected=local[chart].pin(),add=(ro,));local_sources[chart].append((i,o,ro))
        if new:global_m.transaction(expected=global_m.pin(),add=new)
        gains={}
        for chart,m in local.items():
            support_groups={rs[i]['group'] for i,o,ro in local_sources[chart]}
            cal_rows=[(i,cue(q,width)) for i in ca if routes[i]==chart for q in caps[i]];cal_rows=[(i,v) for i,v in cal_rows if v is not None]
            if len(support_groups)<2 or len({rs[i]['group'] for i,v in cal_rows})<2:gains[chart]=0.;continue
            b=np.stack([predicted(base,v) for i,v in cal_rows]);r=np.stack([predicted(m,v) for i,v in cal_rows]);target=Y[[i for i,v in cal_rows]]
            cost=lambda g:float(np.mean((b+g*r-target)**2))
            best=min((0.,.25,.5,1.),key=lambda g:(cost(g),g));gains[chart]=best if best and cost(best)<=.99*cost(0.) else 0.
        test=[(i,cue(q,width)) for i in he for q in caps[i]];test=[(i,v) for i,v in test if v is not None]
        def eval_mode(i,v):
            b=predicted(base,v);g=predicted(global_m,v);chart=routes[i];a=gains.get(chart,0.)
            l=b+a*predicted(local[chart],v) if a else b
            return b,g,l
        before=[eval_mode(i,v) for i,v in test]
        def metrics(z):
            e=np.mean((np.stack(z)-Y[[i for i,v in test]])**2,axis=1)
            return dict(mse=float(np.mean(e)),qualified_mse=float(np.mean([v for v,(i,q) in zip(e,test) if routes[i] is not None])) if any(routes[i] is not None for i,q in test) else None)
        out={name:metrics([r[j] for r in before]) for j,name in enumerate(('frozen_base','global_update','local_residual'))}
        life=dict(qualified=0,stale_rejected=0,protected_local_exact=0,protected_global_changed=0,affected_local_changed=0,affected_global_changed=0)
        if local:
            # Choose nonzero-gain chart with held support, otherwise largest
            # chart; never choose by held outcome or changed-query scores.
            ch=max(sorted(local),key=lambda q:(gains.get(q,0.)>0,sum(routes[i]==q for i,v in test)>0,len(local_sources[q])))
            i,o,ro=local_sources[ch][0];mm=local[ch];mp=mm.pin();gp=global_m.pin()
            old=[(j,v,mm.query(v,expected=mp,expected_encoder=ep)) for j,v in test if routes[j]==ch]
            unaffected=[(j,v,local[routes[j]].query(v,expected=local[routes[j]].pin(),expected_encoder=ep),local[routes[j]].pin()) for j,v in test if routes[j] in local and routes[j]!=ch]
            mm.transaction(expected=mp,retire=((ro.source,ro.source_pin),));global_m.transaction(expected=gp,retire=((o.source,o.source_pin),))
            for j,v,rr in old:
                if rr is not None:
                    assert mm.resolve(rr,v,expected=mm.pin(),expected_encoder=ep,expected_receipt=rr.digest()) is None;life['stale_rejected']+=1
            for j,v,rr,p in unaffected:
                owner=local[routes[j]];assert owner.pin()==p
                if rr is not None:assert owner.resolve(rr,v,expected=p,expected_encoder=ep,expected_receipt=rr.digest()) is not None
            after=[eval_mode(i,v) for i,v in test]
            for (j,v),b,a in zip(test,before,after):
                if routes[j]!=ch:
                    assert np.array_equal(b[2],a[2]);life['protected_local_exact']+=1;life['protected_global_changed']+=int(not np.array_equal(b[1],a[1]))
                else:life['affected_local_changed']+=int(not np.array_equal(b[2],a[2]));life['affected_global_changed']+=int(not np.array_equal(b[1],a[1]))
            life['qualified']=1
        allm[str(width)]=dict(n=len(test),support_sources=len(new),gains=gains,active_queries=sum(gains.get(routes[i],0.)>0 for i,v in test),metrics=out,lifecycle=life)
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},charts=k,dimension=d,physical_qualified={k:sum(routes[i] is not None for i in v) for k,v in split.items() if k!='fit'},models=allm)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1)
        if z is not None and w is not None:r2.append(dict(r,p0=z,p1=w))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (199101,199111,199121,199131,199141,199151):
        v=run(seed,r2,cache,native.initial);panels.append(v);print(seed,v.get('physical_qualified'),{m:z['metrics'] for m,z in v.get('models',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='context-local signed HDC effect over actual caption and measured first .5s pose; frozen shared prior local residual, same-source global update, source retirement exact unrelated chart proof',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
