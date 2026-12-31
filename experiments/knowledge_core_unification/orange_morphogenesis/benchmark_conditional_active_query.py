"""M137 history-conditional physical clarification via actual physical scalar observations.
WISDM unlabelled paired physical geometry, authored cooccurrence token
prior; unsupported cue refused. One to three selected window0 scalar
descriptors, target independently measured window1 latent domain.
Compare passive, random, global fixed information and active posterior
information gain with equal query budget. Not natural-language answers.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD
from .active_physical_query import fit_measurements,entropy
from .conditional_physical_query import fit_conditional

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return rows,x,y,np.asarray([p for p,a in rows])
    f,fx,fy,gf=pack('fit');c,cx,cy,gc=pack('cal');h,hx,hy,gh=pack('held')
    physical=fit_embedding(fx,fy,gf,'pair',seed=seed);_,d,k,centers,_,_=choose_clusters(physical,fx,fy,cx,cy,gc,seed)
    data={}
    for part,rows,x,y in (('fit',f,fx,fy),('cal',c,cx,cy),('held',h,hx,hy)):
        a=nearest(physical.transform(x,d),centers);b=nearest(physical.transform(y,d),centers)
        data[part]=[(code,x[i],int(b[i]),bool(a[i]==b[i])) for i,(p,code) in enumerate(rows)]
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));tokens={p:set(n.ids(p)) for p in phrases}
    support={}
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
    # Predeclared accelerometer/gyro/amplitude/spectral descriptors.
    # No held dependent feature selection or full vector given at query.
    indices=tuple(i*20+j for i in range(12) for j in (0,1,3,14,16,19))+tuple(range(240,256))
    stable=[(x,z) for code,x,z,ok in data['fit'] if ok];mm=fit_measurements(np.stack([x for x,z in stable]),[z for x,z in stable],k,indices)
    conditional=fit_conditional(np.stack([x for x,z in stable]),[z for x,z in stable],k,indices)
    global_prior=np.bincount([z for x,z in stable],minlength=k)+1.;global_prior=global_prior/global_prior.sum()
    fixed=[];p=global_prior
    # Fixed schedule selected only from FIT marginal expected info.
    for _ in range(4):q,_=mm.select(p,fixed);fixed.append(q)
    def calibrate(mode,budget):
        out=[]
        for i,(code,x,z,stable) in enumerate(data['cal']):
            for ix in (3,4):
                p=prior(FORMS[code][ix])
                if p is None:continue
                q,_=update(p,x,mode,budget,i);out.append((float(q.max()),int(np.argmax(q)==z and stable)))
        if not out:return None
        a=np.asarray(out,float);good=a[:,1]==1;bad=a[:,1]==0;th=float(np.nextafter(a[bad,0].max(),np.inf)) if np.any(bad) else 0.
        return th if np.sum((a[:,0]>=th)&good)>=2 else None
    def update(p,x,mode,budget,row):
        selected=[];history=()
        if mode=='random':rr=np.random.default_rng(seed+row+1011);order=list(map(int,rr.permutation(len(indices))[:budget]))
        for step in range(budget):
            if mode=='conditional':
                res=conditional.select(p,history)
                if res is None:break
                q,gain=res
            elif mode=='active':
                res=mm.select(p,selected)
                if res is None:break
                q,gain=res
            elif mode=='fixed':q=fixed[step]
            else:q=order[step]
            selected.append(q)
            if mode=="conditional":p,history=conditional.update(p,history,q,float(x[indices[q]]))
            else:p=mm.update(p,q,float(x[indices[q]]))
        return p,selected
    results={}
    for mode in ('active','conditional','fixed'):
        for budget in (1,2,3,4):
            th=calibrate(mode,budget);out={}
            for name,ix in (('seen',0),('anchor',5),('synonym',6)):
                total=accepted=stable_n=top1=top2=top4=qualified_good=qualified_wrong=0;ent=[];gain=[];queries=[]
                for i,(code,x,z,stable) in enumerate(data['held']):
                    total+=1;p=prior(FORMS[code][ix])
                    if p is None:continue
                    accepted+=1;h0=entropy(p);q,selected=update(p,x,mode,budget,i);ent.append(entropy(q));gain.append(h0-entropy(q));queries.append(len(selected));order=np.argsort(q)[::-1]
                    if stable:stable_n+=1;top1+=int(order[0]==z);top2+=int(z in order[:2]);top4+=int(z in order[:4])
                    if th is not None and float(q.max())>=th:
                        if stable and order[0]==z:qualified_good+=1
                        else:qualified_wrong+=1
                out[name]=dict(total=total,accepted=accepted,stable_accepted=stable_n,top1=top1,top2=top2,top4=top4,qualified_good=qualified_good,qualified_wrong=qualified_wrong,mean_entropy=float(np.mean(ent)) if ent else None,mean_entropy_reduction=float(np.mean(gain)) if gain else None,queries=sum(queries))
            results[mode+'_'+str(budget)]=dict(cal_confidence=th,held_unsupported_accept=sum(prior(p) is not None for p in HELD_BAD),conditions=out)
    return dict(seed=seed,k=k,dim=d,features=len(indices),fixed_schedule=[indices[i] for i in fixed],support_gate=gate,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (124101,124111,124121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='history-conditional FIT likelihood with Dirichlet backoff vs naive active/fixed, real scalar observation and independent target',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
