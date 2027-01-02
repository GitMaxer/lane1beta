"""Fresh actual synchronized view domains, observed actor/activity matching."""
import argparse,json,time
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import numpy as np
from ..goa_orange.benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA,SENSORS
from ..goa_orange.prepare_pamap2_sync import PAMAP2_SHA
from .benchmark_wisdm_phase_residual import filehash,weight,standard,ridge,LAMS,endpoint_hash
from .benchmark_wisdm_candidate_set import score
from .contrastive_orientation import dataset,fit_contrastive
from .benchmark_contrastive_wisdm import inventories,select_mrr,REGS
SEEDS={'MHEALTH':(27201,27203,27207,27209,27211,27213),'PAMAP2':(27221,27223,27227,27229,27231,27233)}

def prepare(mhealth,pamap,out):
    mh,missing=extract_mhealth(mhealth);p=json.loads(pamap.read_bytes());assert p['archive_sha']==PAMAP2_SHA
    domains={'MHEALTH':mh,'PAMAP2':[(u,a,s,np.asarray(x))for u,a,s,x in p['rows']if a in p['common_activities']]}
    out.mkdir(parents=True,exist_ok=True);cases=[]
    for domain,rows in domains.items():
        by=defaultdict(list)
        for u,a,start,x in rows:by[u,a].append(np.asarray(x))
        data={k:np.mean(v,axis=0)for k,v in by.items()if len(v)==4}
        actors=sorted({u for u,a in data});acts=sorted({a for u,a in data});assert len(actors)==(10 if domain=='MHEALTH'else 8)
        names=SENSORS if domain=='MHEALTH'else ('hand','chest','ankle')
        for seed in SEEDS[domain]:
            rng=np.random.default_rng(seed);g=rng.permutation(actors);aa=rng.permutation(acts);nfit=6 if domain=='MHEALTH'else 4
            split={'fit':tuple(map(int,g[:nfit])),'sel':tuple(map(int,g[nfit:nfit+2])),'held':tuple(map(int,g[nfit+2:]))}
            known=tuple(map(str,aa[:8 if domain=='MHEALTH'else 6]))
            for s in range(3):
                for t in range(3):
                    if s==t:continue
                    source,target=names[s],names[t];stem=f'{domain}-{seed}-{s}-{t}';src={};manifest=dict(domain=domain,seed=seed,source=source,target=target,groups=split,known=known)
                    for k,group in split.items():
                        keys=sorted(k0 for k0 in data if k0[0]in group and(k=='held'or str(k0[1])in known))
                        X=np.asarray([data[q][s]for q in keys]);Y=np.asarray([data[q][t]for q in keys]);gg=np.asarray([u for u,a in keys]);ac=np.asarray([str(a)for u,a in keys]);ids=np.asarray([f'{u}:{a}'for u,a in keys])
                        src.update({k+'_x':X,k+'_g':gg,k+'_a':ac,k+'_ids':ids,k+'_pins':np.asarray([endpoint_hash(u,a,source,x)for u,a,x in zip(gg,ac,X)])})
                        path=out/(stem+'-'+k+'-target.npz');np.savez(path,y=Y,ids=ids,pins=np.asarray([endpoint_hash(u,a,target,y)for u,a,y in zip(gg,ac,Y)]));manifest.update({k+'_target':path.name,k+'_sha':filehash(path)})
                    path=out/(stem+'-src.npz');np.savez(path,**src);manifest.update(source_file=path.name,source_sha=filehash(path));cases.append(manifest)
    (out/'manifest.json').write_text(json.dumps(dict(mhealth_sha=MHEALTH_SHA,pamap_sha=PAMAP2_SHA,pamap_descriptor_sha=filehash(pamap),mhealth_windows=len(mh),pamap_common_windows=len(domains['PAMAP2']),cases=cases),indent=2,sort_keys=True))

def cca(X,Y,g,fraction,rank):
    w=weight(g);d=X.shape[1];t=Y.shape[1];XX=X.T@(w[:,None]*X);YY=Y.T@(w[:,None]*Y)
    def invsqrt(C):
        ev,U=np.linalg.eigh(C+fraction*max(np.trace(C)/len(C),1e-8)*np.eye(len(C)));return (U/np.sqrt(np.maximum(ev,1e-12)))@U.T
    L,R=invsqrt(XX),invsqrt(YY);u,s,v=np.linalg.svd(L@(X.T@(w[:,None]*Y))@R,full_matrices=False)
    A=L@u[:,:rank];B=R@v[:rank].T
    return (lambda x,y:score('raw',x@A,y@B)),A.nbytes+B.nbytes

def fit_select(X,Y,g,U,V,sg,mode,source,target,fitY):
    p=dataset(X,fitY,g,mode);options=[];t=time.perf_counter()
    for reg in REGS:
        m=fit_contrastive(X,fitY,g,mode=mode,source_view=source,target_view=target,reg=reg,maxiter=256,_prepared=p)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target)
        options.append((select_mrr(fn,U,V,sg),reg,m,fn))
    sel,reg,m,fn=max(options,key=lambda z:(z[0],z[1]));return fn,m.model_bytes,(time.perf_counter()-t)*1000,dict(reg=reg,converged=m.converged,steps=m.steps,select_mrr=sel,coefficients=m.coefficients)

def measure(rows):
    rank=[];groups={}
    for q in rows:
        a=np.array(q.distances);i=q.candidates.index(q.observed);r=int(np.sum(a<=a[i]));rank.append(r);groups.setdefault(q.group,[]).append(r)
    return dict(rows=len(rank),actors=len(groups),top1=sum(r==1 for r in rank),mrr=float(np.mean(1./np.asarray(rank))),actor_mrr=float(np.mean([np.mean(1./np.asarray(v))for v in groups.values()])),mean_rank=float(np.mean(rank)))
def run(root,meta):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','held')];assert all(not sets[i]&sets[j]for i in range(3)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);xm,xs=standard(S['fit_x'],w);Ty=target('fit');ym,ys=standard(Ty,w)
    X={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','held')};Y={'fit':(Ty-ym)/ys,'sel':(target('sel')-ym)/ys}
    norm_bytes=sum(v.nbytes for v in (xm,xs,ym,ys));source=meta['source'];target_view=meta['target'];D=X['fit'].shape[1];T=Y['fit'].shape[1];budget=8*(D*T+T)
    identity=lambda x,y:score('raw',x,y);arms={'raw_identity':(identity,0,0.,None)}
    options=[]
    for lam in LAMS:
        W,mx,my=ridge(X['fit'],Y['fit'],g,lam);b=my-mx@W;fn=lambda x,y,W=W,b=b:score('raw',x@W+b,y);options.append((select_mrr(fn,X['sel'],Y['sel'],sg),lam,fn))
    _,lam,fn=max(options,key=lambda x:(x[0],x[1]));arms['raw_affine']=(fn,budget,0.,{'lambda':lam})
    opts=[];maxrank=min(D,T,budget//(8*(D+T)))
    for rank in sorted({1,max(1,maxrank//2),maxrank}):
        for lam in LAMS:
            fn,size=cca(X['fit'],Y['fit'],g,lam,rank);opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),-size,lam,rank,fn))
    _,negsize,lam,rank,fn=max(opts,key=lambda x:(x[0],x[1],x[2]));arms['cca_budget']=(fn,-negsize,0.,{'lambda':lam,'rank':rank})
    rng=np.random.default_rng(meta['seed']+1234);Sy=Y['fit'].copy();mismatch=0
    for actor in sorted(set(g)):
        ids=np.flatnonzero(g==actor);shift=1+int(rng.integers(max(1,len(ids)-1)));perm=np.roll(ids,shift);mismatch+=int((perm!=ids).sum());Sy[ids]=Y['fit'][perm]
    for mode in ('raw_diagonal','cross_diagonal','cross_full'):
        for sham in ((False,True)if mode=='cross_full'else(False,)):
            fn,size,ms,info=fit_select(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,mode,source,target_view,Sy if sham else Y['fit']);info['shuffled_rows']=mismatch if sham else 0
            arms[mode+('_shuffled'if sham else '')]=(fn,size,ms,info)
    commitment=sha256(json.dumps({arm:(size,info)for arm,(_,size,ms,info)in arms.items()},sort_keys=True).encode()+X['held'].tobytes()).hexdigest()
    HY=(target('held')-ym)/ys;known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool);results=[]
    for name,(fn,size,ms,info)in arms.items():
        for scope,q,pool in (('known',known,known),('unseen',~known,~known),('mixed',allh,allh)):
            rows,elapsed,N,digest=inventories(fn,X['held'],HY,S['held_g'],q,pool,meta['seed'],scope)
            results.append(dict(arm=name,scope=scope,metrics=measure(rows),model_bytes=size,normalization_bytes=norm_bytes,fit_ms=ms,fit_info=info,score_ms=elapsed,comparisons=N,score_sha=digest,execution_permitted=False))
    return dict(seed=meta['seed'],source=source,target=target_view,domain=meta['domain'],commitment=commitment,results=results)
def main():
    a=argparse.ArgumentParser();a.add_argument('--mhealth',type=Path);a.add_argument('--pamap',type=Path);a.add_argument('--shards',type=Path,required=True);p=a.parse_args()
    if p.mhealth:prepare(p.mhealth,p.pamap,p.shards)
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for m in manifest['cases']:
        rows.append(run(p.shards,m));print(m['domain'],m['seed'],m['source'],m['target'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
