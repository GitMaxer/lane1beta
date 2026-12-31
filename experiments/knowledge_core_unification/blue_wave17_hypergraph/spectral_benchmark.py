"""Fresh source-disjoint matched controls for higher-order character inference."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark import fixture,FACETS
from .hypergraph import fit,observations,conditional_joint
from .spectral import fit_spectral,joint,candidate

def flat_budget(p,n):
    p=p.ravel();n=min(n,len(p)-1);idx=np.argsort(-p,kind='stable')[:n]
    q=np.full_like(p,(1-p[idx].sum())/(len(p)-n));q[idx]=p[idx]
    return q

def dense_joint(model,arrays,cue,targets):
    out=np.ones((3,)*len(targets))
    for b,a in zip(model.blocks,arrays):
        axes=tuple(model.facets[i] for i in b.axes);selection=tuple(cue.get(i,slice(None)) for i in axes)
        if np.asarray(b.counts).reshape((3,)*len(axes))[selection].sum()==0:return None
        q=a[selection];q=q/q.sum();missing=tuple(i for i in axes if i not in cue);keep=tuple(i for i in targets if i in missing)
        if not keep:continue
        q=q.sum(axis=tuple(j for j,i in enumerate(missing) if i not in keep));ordered=tuple(i for i in missing if i in keep)
        q=q.transpose(tuple(ordered.index(i) for i in keep));out*=q.reshape(tuple(3 if i in keep else 1 for i in targets))
    return out

def run(seed,kind):
    owner,fq,cq,held,hq,order=fixture(seed,kind,144,72,96);model,_,cal=fit(owner,fq,cq,FACETS);plan=fit_spectral(owner,model,fq,cq)
    rows=observations(held,hq,FACETS,'validate');counts=[b.array(model.alpha) for b in model.blocks]
    low=[candidate(b,model.alpha,len(s.terms),mode='low_order').dense() for b,s in zip(model.blocks,plan.spectra)]
    # Flat compressed control gets equal-or-greater numeric budget: one uint16
    # index and float64 per retained cell, one implicit uniform tail value.
    sparse=[flat_budget(p,max(0,s.bytes//10)).reshape(p.shape) for p,s in zip(counts,plan.spectra)]
    spectral_arrays=[s.dense() for s in plan.spectra]
    fn={'count':lambda cue,targets,loc:conditional_joint(owner,model,cue,targets,location=loc)[1],
        'spectral':lambda cue,targets,loc:joint(owner,model,plan,cue,targets,location=loc)[1],
        'spectral_dense':lambda cue,targets,loc:dense_joint(model,spectral_arrays,cue,targets),
        'same_terms_low_order':lambda cue,targets,loc:dense_joint(model,low,cue,targets),
        'sparse_flat':lambda cue,targets,loc:dense_joint(model,sparse,cue,targets)}
    rng=np.random.default_rng(seed+981);metrics={k:dict(correct=0,topset_correct=0,ties=0,refused=0,nll=0.,nll_with_uniform_refusal=0.,times=[]) for k in fn};maxerr=0
    for i,r in enumerate(rows):
        # One/two/three hidden facets, source-disjoint entity. No target ID supplied.
        hidden=tuple(sorted(map(int,rng.choice(len(FACETS),1+i%3,replace=False))));targets=tuple(FACETS[j] for j in hidden);cue={f:v for j,(f,v) in enumerate(zip(FACETS,r.labels)) if j not in hidden};y=tuple(r.labels[j] for j in hidden);pred={}
        for k,f in fn.items():
            t=time.perf_counter();q=f(cue,targets,r.location);m=metrics[k];m['times'].append((time.perf_counter()-t)*1e3);pred[k]=q
            if q is None:m['refused']+=1;m['nll_with_uniform_refusal']+=len(hidden)*float(np.log(3));continue
            v=float(q[y]);m['nll']-=float(np.log(max(1e-300,v)));m['nll_with_uniform_refusal']-=float(np.log(max(1e-300,v)));top=np.isclose(q,q.max(),rtol=0.,atol=1e-12);m['ties']+=int(top.sum()>1);m['topset_correct']+=int(top[y]);m['correct']+=int(top[y] and top.sum()==1)
        if pred['spectral'] is not None:maxerr=max(maxerr,float(np.max(abs(pred['spectral']-pred['spectral_dense']))))
    for m in metrics.values():m['median_ms']=float(np.median(m.pop('times')));m['total']=len(rows)
    return dict(seed=seed,kind=kind,chosen=model.method,partition=[b.axes for b in model.blocks],terms=plan.calibration,spectral_numeric_bytes=plan.bytes,count_dense_numeric_bytes=sum(len(b.counts)*8 for b in model.blocks),count_sparse_numeric_bytes=int(sum(np.count_nonzero(b.counts)*10 for b in model.blocks)),spectral_plus_count_bytes=plan.bytes+sum(len(b.counts)*8 for b in model.blocks),exact_spectral_contraction_maxerr=maxerr,metrics=metrics,actual_hkb_source_count=624,native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
    for seed in (11113,11117,11131):
        for kind in ('parity','parity-noisy','null','dense'):
            r=run(seed,kind);rows.append(r);print(seed,kind,r['chosen'],r['spectral_numeric_bytes'],{k:(v['correct'],v['refused'],round(v['nll_with_uniform_refusal'],2)) for k,v in r['metrics'].items()},flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
