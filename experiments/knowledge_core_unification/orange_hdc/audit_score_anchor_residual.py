import argparse,hashlib,json,time
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from native_flat_scope import require,t_sha
from score_anchor_residual import center,fit_bound,apply
def extract(panel,w,sids):
    out={}
    for sid in sids:
        q=panel[sid];r=q['rows'][0]
        require(r['position']==0 and 'feature'in r and r['eventful'],'archived real eventful first feature')
        f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'original feature pin')
        s=f@w;require(t_sha(s)==r['scores_sha'] and int(s.argmax())==r['winner'],'original full score and winner pin')
        out[sid]=dict(f=f.double(),s=s.double(),target=int(r['target']),actual_full=bool(q['correct']))
    return out
def metrics(score,target,reference=None):
    v=score.clone();v[target]=-torch.inf
    return dict(correct=int(score.argmax())==target,winner=int(score.argmax()),margin=float(score[target]-v.max()),rms_to_old=None if reference is None else float(center(score-reference).square().mean().sqrt()))
def perturb(x,mag,g):
    d=torch.randn(x.shape,generator=g,dtype=x.dtype);d=d/d.norm()*x.norm()*mag;return x+d
def experiment(path,archive,manifest,assets,initial=None):
    raw=path.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text())
    require(x['status']=='complete' and x['root_restored'] and x['seed']==m['seed'],'complete actual original owner')
    if initial is None:
        e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
        try:initial=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
        finally:bundle.close()
    w=initial.clone();a=x['B_arms']['identity_context'];ra=replay(w,x['A_lessons']);w0=w.clone()
    A=x['A'];AH=x['AH'];B=x['B']+x['BH'];old=extract(x['A_evaluations']['A6'],w0,A+AH)
    rb=replay(w,a['lessons']);cur=extract(a['evaluations']['B3'],w,A+AH+B)
    require(all(old[k]['target']==cur[k]['target']for k in A+AH),'same source evaluation target only')
    W=w.double();W0=w0.double();out={}
    def fit_eval(fit,held,label,noise=False):
        X=torch.stack([cur[s]['f']for s in fit]);R=torch.stack([center(old[s]['s']-cur[s]['s'])for s in fit])
        f0=fit_bound(X,R,'pinv');f1=fit_bound(X,R,'ridge')
        # roll only across fixed source order; never use answer to choose permutation.
        sham=fit_bound(X,torch.roll(R,1,0),'ridge');rows=[]
        ids=fit+held+B if label=='all_train' else held
        g=torch.Generator().manual_seed(22711)
        for sid in ids:
            z=cur[sid];f=z['f'];reference=old[sid]['s']if sid in old else None;y=z['target']
            def eval_one(ff,mag):
                base=ff@W
                # score exact pin asserted before double-type diagnostic; retain original FP32 values at zero.
                if mag==0:base=z['s']
                methods={'stock':base,'frozen_A6_W':ff@W0,'mean_residual':base+R.mean(0)}
                meta={}
                for name,lf,guard in [('pinv',f0,False),('ridge',f1,False),('ridge_guard',f1,True),('shuffled_ridge',sham,False)]:
                    delta,md=apply(ff,lf,X,guard);methods[name]=base+delta;meta[name]=md
                # B always receives stock on scoped candidates; below global values are OFF-SCOPE controls only.
                return dict(source=sid,fit=sid in fit,held=sid in held,old=sid in old,noise=mag,methods={k:metrics(v,y,reference)for k,v in methods.items()},gate=meta,scoped_B_pin_exact=(sid in B and mag==0))
            rows.append(eval_one(f,0.))
            if noise and sid in held:
                for mag in (.001,.005,.01,.025):rows.append(eval_one(perturb(f,mag,g),mag))
        return dict(fit_ids=fit,held_ids=held,rank=f0[2],sv=torch.linalg.svdvals(X).tolist(),factor_FP32_bytes=(X.shape[1]+R.shape[1])*len(fit)*4,rows=rows)
    out['all_train']=fit_eval(A,AH,'all_train',True)
    out['leave_wrapper_out']=[fit_eval([s for s in A if s!=t],[t],'loo')for t in A]
    out['leave_context_out']=[fit_eval([s for s in A if s.split('-')[1]==ctx],[s for s in A+AH if s.split('-')[1]!=ctx],'lco')for ctx in ('0','1')]
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],initial_W=t_sha(initial),A6_derived_W=t_sha(w0),B3_derived_W=t_sha(w),actual_replay_updates=len(ra)+len(rb),actual_first_score_pins=len(old)+len(cur),observed_full_A_before=sum(v['actual_full']for v in old.values()),observed_full_A_after=sum(cur[k]['actual_full']for k in A+AH),fits=out),initial
def main(out,root,data,assets):
    panels=[('HDC22_NATIVE_8921.json','orange-hdc166-source8921.tdr','HDC166_SOURCE_8921.json'),('HDC22_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json'),('HDC205_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json')]
    rows=[];cache={}
    for f,a,m in panels:
        x,init=experiment(root/f,data/a,root/m,assets,cache.get(a));cache[a]=init;rows.append(x);print(f,x['actual_replay_updates'],flush=True)
    out.write_text(json.dumps(dict(status='complete',runs=rows,no_native_return=True,first_scores_only=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('out','root','data','assets'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);main(a.out,a.root,a.data,a.assets)
