"""M140 FIT-only measurement likelihoods, independent CAL stopping policy.
Precompute sequential observations (only chosen scalar per step); select
confidence/gain/budget on CAL utility with explicit acquisition cost;
HELD compares adaptive vs fixed budgets. Cue support gate unchanged.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .active_physical_query import fit_measurements

def choose_stop(paths,cost=.025):
    # Paths contain CAL predictions, confidence and estimated next gain.
    # No held truth or post-selection choice.
    opts=[]
    for budget in (0,1,2,3,4):
        for conf in (.6,.75,.9,.95,1.1):
            for min_gain in (0.,.025,.05,.1,.2):
                correct=queries=0
                for path,target,stable in paths:
                    index=stop(path,budget,conf,min_gain);correct+=int(stable and int(np.argmax(path[index][0]))==target);queries+=index
                utility=(correct-cost*queries)/max(1,len(paths))
                opts.append((utility,-queries,correct,budget,conf,min_gain))
    utility,nq,correct,budget,conf,gain=max(opts)
    return dict(budget=budget,confidence=conf,min_gain=gain,cal_utility=utility,cal_correct=correct,cal_queries=-nq)
def stop(path,budget,confidence,min_gain):
    for i,(p,g) in enumerate(path[:budget+1]):
        if i==budget or p.max()>=confidence or g<min_gain:return i
    return min(budget,len(path)-1)

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1));return rows,x,y,np.asarray([p for p,a in rows])
    f,fx,fy,gf=pack('fit');c,cx,cy,gc=pack('cal');h,hx,hy,gh=pack('held')
    physical=fit_embedding(fx,fy,gf,'pair',seed=seed);_,d,k,centers,_,_=choose_clusters(physical,fx,fy,cx,cy,gc,seed)
    data={}
    for part,rows,x,y in (('fit',f,fx,fy),('cal',c,cx,cy),('held',h,hx,hy)):
        a=nearest(physical.transform(x,d),centers);b=nearest(physical.transform(y,d),centers)
        data[part]=[(code,x[i],int(b[i]),bool(a[i]==b[i])) for i,(p,code) in enumerate(rows)]
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));tokens={p:set(n.ids(p)) for p in phrases};support={}
    for code,x,z,stable in data['fit']:
        if stable:
            for p in FORMS[code][:3]:support.setdefault(p,np.zeros(k))[z]+=1
    unique=sorted(support);counts=np.stack([support[p] for p in unique])
    def scores(p):return np.asarray([len(tokens[p]&tokens[q])/max(len(tokens[p]|tokens[q]),1) for q in unique])
    gate=float(np.nextafter(max(scores(p).max() for p in CAL_BAD),np.inf))
    def prior(p):
        s=scores(p);m=float(s.max())
        if m<gate:return None
        v=np.exp((s-m)/.05)@counts;return v/v.sum()
    indices=tuple(i*20+j for i in range(12) for j in (0,1,3,14,16,19))+tuple(range(240,256));stable=[(x,z) for code,x,z,ok in data['fit'] if ok];mm=fit_measurements(np.stack([x for x,z in stable]),[z for x,z in stable],k,indices)
    def trajectory(p,x):
        history=[];out=[]
        for i in range(5):
            q,g=mm.select(p,history);out.append((p,float(g)))
            if i==4:break
            history.append(q);p=mm.update(p,q,float(x[indices[q]]))
        return out
    cal=[]
    for code,x,z,stable in data['cal']:
        for i in (3,4):
            p=prior(FORMS[code][i])
            if p is not None:cal.append((trajectory(p,x),z,stable))
    policy=choose_stop(cal);held={}
    for name,i in (('seen',0),('anchor',5),('synonym',6)):
        paths=[]
        for code,x,z,stable in data['held']:
            p=prior(FORMS[code][i])
            if p is not None:paths.append((trajectory(p,x),z,stable))
        result={}
        for arm in ('adaptive','fixed0','fixed1','fixed2','fixed3','fixed4'):
            queries=correct=stable_n=top2=0
            for path,target,stable in paths:
                index=stop(path,policy['budget'],policy['confidence'],policy['min_gain']) if arm=='adaptive' else int(arm[-1]);p=path[index][0];queries+=index
                if stable:stable_n+=1;correct+=int(np.argmax(p)==target);top2+=int(target in np.argsort(p)[-2:])
            result[arm]=dict(accepted=len(paths),stable_accepted=stable_n,correct=correct,top2=top2,queries=queries,mean_queries=queries/max(1,len(paths)))
        held[name]=result
    return dict(seed=seed,k=k,dim=d,policy=policy,held_unsupported_accept=sum(prior(p) is not None for p in HELD_BAD),held=held)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (124101,124111,124121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='CAL-selected adaptive stopping of actual physical scalar queries, explicit measurement cost, held-independent policy',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
