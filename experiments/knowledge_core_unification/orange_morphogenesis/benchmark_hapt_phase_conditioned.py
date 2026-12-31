"""M304 phase-conditioned recurrent dynamics in independent HAPT modality.
Known ordinal forecast step, not an observed action or hidden future label.
FIT one actual randomly selected transition per episode, same data across
pooled, bias, linear interaction, and phase-private candidates. CAL evaluates
whole observed trajectories with group balance; held source actors unused.
Compare full-budget variants separately and direct horizon source models.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .grouped_derived_field import GroupedDerivedField
from .derived_experience_field import signed
from ..hkb.body import _receipt
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def sequences(events,users):
    out=[]
    for (u,a),r in sorted(events.items()):
        if u not in users:continue
        raw=np.concatenate((r['before'],r['motion'],r['after']));n=38;left=int(np.clip(len(r['before'])+len(r['motion'])//2-2*n,0,max(0,len(raw)-4*n)))
        if len(raw)<4*n:continue
        def state(x):
            v=x.copy();v[:,3:]/=2.;y=np.stack([np.interp(np.linspace(0,len(v)-1,7),np.arange(len(v)),v[:,j]) for j in range(6)],axis=1).ravel();acc=np.linalg.norm(v[:,:3],axis=1);gyro=np.linalg.norm(v[:,3:],axis=1);extra=[acc.mean(),acc.std(),gyro.mean(),gyro.std(),np.linalg.norm(np.diff(v[:,:3],axis=0),axis=1).mean()];return np.tanh(np.r_[y,extra])
        s=np.stack([state(raw[left+j*n:left+(j+1)*n]) for j in range(4)]);assert s.shape==(4,47);out.append(dict(group=str(u),pin=sha256((r['source']+':observed-temporal-'+str(left)).encode()).hexdigest(),values=s))
    return out

def run(seed,seq):
    rng=np.random.default_rng(seed);G=np.array([s['group'] for s in seq]);groups=list(rng.permutation(np.unique(G)));n=len(groups);sets=[groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):]];fi=[];ca=[]
    for ids,gs in ((fi,sets[0]),(ca,sets[1])):
        for g in gs:ids.extend(rng.permutation(np.flatnonzero(G==g))[:4].tolist())
    he=np.flatnonzero(np.isin(G,sets[2]));scope='hapt-inertial-compose';context='observed-38sample-50hz-v1';preds=('next-window','two-windows','three-windows');entries=[];identities=['sensor'];selected=set();by={k:[] for k in preds}
    def enc(v):
        f={};level={}
        for j,z1 in enumerate(v):f[LABELS[j]]=[max(-float(z1),0),1-abs(float(z1)),max(float(z1),0)];level[LABELS[j]]=int(np.floor(63*abs(z1)))
        return f,level
    for part,ids in [('fit',fi),('validate',ca)]:
        for i in ids:
            r=seq[i];z=r['values'];phase=int(rng.integers(3))
            for k,edges in ((preds[0],((0,1),(1,2),(2,3))),(preds[1],((0,2),)),(preds[2],((0,3),))):
                for a,b in edges:
                    key='hapt-'+sha256((r['pin']+':'+str(a)+':'+str(b)).encode()).hexdigest();identities.append(key);f,fl=enc(z[a]);t,tl=enc(z[b]);entries.append((k,event(key,r['group'],key,k,'sensor',partition=part,scope=scope,context=context,time=int(i)*4+a,before=f,after=t,before_levels=fl,after_levels=tl)))
                    if k==preds[0] and a==phase:selected.add(key)
    core=ExperienceCore(KnowledgeBody('hapt-compose-v1',identities,{k:('prior','future') for k in preds},deep_limit=4096),'hapt-compose',scope=scope);r=[]
    for start in range(0,len(entries),256):r.extend(x.receipt for x in core.revise(tuple(v for _,v in entries[start:start+256]),expected_digest=core.digest()))
    for (k,_),receipt in zip(entries,r):by[k].append(receipt)
    assert len(r)==len(entries);g=core.digest();kw=dict(expected_generation=g,scope=scope,context=context);full={k:GroupedDerivedField(core,tuple(v),predicate=k,**kw) for k,v in by.items()};single_r=tuple(v for v in by[preds[0]] if v[0] in selected)
    # Receipts use canonical source identity, assert exact equal packet budget.
    if len(single_r)!=len(fi)+len(ca):
        _,body=core.views();single_r=tuple(v for v in by[preds[0]] if body._active[v[0]][1].event in selected)
    assert len(single_r)==len(fi)+len(ca);single=GroupedDerivedField(core,single_r,predicate=preds[0],**kw);z=np.stack([seq[i]['values'] for i in he]);q=z[:,0];_,ix,count=np.unique(G[he],return_inverse=True,return_counts=True);w=1./count[ix];_,body=core.views();cal_rows={};fit={'equal':[],'full':[]};selected_ids={v[0] for v in single_r}
    for r1 in by[preds[0]]:
        a=body._active.get(r1[0]);assert a is not None and _receipt(a[0])==r1 and body._atlas.current(body._owner,a[0]);o=a[1];t,phase=divmod(o.time,4);assert phase in (0,1,2);x,y=signed(o.before),signed(o.after)
        if o.partition=='validate':cal_rows.setdefault((o.group,t),{})[phase]=(x,y)
        else:
            fit['full'].append((x,y,phase,o.group))
            if r1[0] in selected_ids:fit['equal'].append((x,y,phase,o.group))
    C=[];cg=[]
    for (gr,t),r1 in sorted(cal_rows.items()):
        assert set(r1)=={0,1,2};np.testing.assert_array_equal(r1[0][1],r1[1][0]);np.testing.assert_array_equal(r1[1][1],r1[2][0]);C.append(np.stack((r1[0][0],r1[0][1],r1[1][1],r1[2][1])));cg.append(gr)
    C=np.stack(C);_,ix,count=np.unique(cg,return_inverse=True,return_counts=True);cw=1./count[ix]
    def design(x,p,mode):
        p=np.broadcast_to(np.asarray(p,dtype=float),x.shape[:-1]);A=np.concatenate((np.ones(x.shape[:-1]+(1,)),x),axis=-1);u=p-1.
        if mode=='pooled':return A
        if mode=='bias':return np.concatenate((A,u[...,None],(u*u)[...,None]),axis=-1)
        if mode=='interaction':return np.concatenate((A,u[...,None]*A,(u*u)[...,None]),axis=-1)
        return np.concatenate((A,(p==0)[...,None]*A,(p==2)[...,None]*A),axis=-1)
    def mse(x,y,weights):return float(np.average(np.mean((x-y)**2,axis=1),weights=weights))
    def recurse(x,W,mode):
        out=[];cur=x.copy()
        for p in range(3):cur=np.clip(cur+design(cur,p,mode)@W,-1,1);out.append(cur)
        return out
    result={}
    for budget,rs in fit.items():
        X,Y,P,gg=zip(*rs);X=np.stack(X);Y=np.stack(Y);P=np.asarray(P);_,ix,count=np.unique(gg,return_inverse=True,return_counts=True);fw=1./count[ix];R=Y-X;_,_,V=np.linalg.svd(R*np.sqrt(fw[:,None]),full_matrices=False);results={}
        for mode in ('pooled','bias','interaction','private'):
            A=design(X,P,mode);G1=A.T@(A*fw[:,None]);H=A.T@(R*fw[:,None]);opts=[]
            for lam in (.1,1.,10.,100.):
                for shrink in ((1.,) if mode=='pooled' else (1.,4.,16.)):
                    penalty=np.full(A.shape[1],lam);penalty[48:]*=shrink;base=np.linalg.solve(G1+np.diag(penalty),H)
                    for k in (0,4,8,14,47):
                        vv=V[:k].T;W=(base@vv)@vv.T;p=recurse(C[:,0],W,mode);loss=float(np.mean([mse(v,C[:,j+1],cw) for j,v in enumerate(p)]));opts.append((loss,lam,shrink,k,W))
            l,lam,shrink,k,W=min(opts,key=lambda x:x[:4]);p=recurse(q,W,mode);results[mode]=dict(cal_loss=l,ridge=lam,phase_shrink=shrink,rank=k,source_count=len(rs),held=[mse(v,z[:,j+1],w) for j,v in enumerate(p)])
        winner=min(results,key=lambda m:(results[m]['cal_loss'],m));results['selected']=dict(mode=winner,**results[winner]);result[budget]=results
    p=q.copy();s=q.copy();baseline={'full':[],'equal':[],'direct':[],'persistence':[]}
    for j,k in enumerate(preds,1):
        p=full[preds[0]].predict(core,p,expected_generation=g);s=single.predict(core,s,expected_generation=g);d=full[k].predict(core,q,expected_generation=g)
        for name,v in [('full',p),('equal',s),('direct',d),('persistence',q)]:baseline[name].append(mse(v,z[:,j],w))
    assert core.digest()==g;return dict(seed=seed,groups=[len(x) for x in sets],held_sequences=len(he),fit_sequences=len(fi),cal_sequences=len(ca),source_receipts=len(r),equal_source_count=len(single_r),results=result,baseline=baseline)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ev,users=load(a.assets/'hapt'/'hapt.zip');seq=sequences(ev,users);panels=[]
    for seed in (304101,304111,304121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HAPT HKB phase-conditioned temporal recurrence, one-transition matched source budget, independent held actors and CAL phase/rank selection',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,total_sequences=len(seq),participants=len(users),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
