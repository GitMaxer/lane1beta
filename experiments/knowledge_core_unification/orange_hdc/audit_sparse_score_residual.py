"""Exact archived full score replay, then bound-certified sparse dual residual."""
from pathlib import Path
import argparse,json,hashlib
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract,perturb,metrics
from score_anchor_residual import center
from sparse_score_certificate import build,certified_score
from native_flat_scope import require,t_sha
KS=(0,8,16,32,64,128,256,512,1024,50257)
def run(path,archive,manifest,assets,initial=None):
    raw=path.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text())
    require(x['status']=='complete' and x['root_restored'] and x['seed']==m['seed'],'complete source exact owner')
    if initial is None:
        e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
        try:initial=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
        finally:bundle.close()
    w=initial.clone();a=x['B_arms']['identity_context'];ra=replay(w,x['A_lessons']);w0=w.clone()
    A=x['A'];AH=x['AH'];B=x['B']+x['BH'];old=extract(x['A_evaluations']['A6'],w0,A+AH)
    rb=replay(w,a['lessons']);cur=extract(a['evaluations']['B3'],w,A+AH+B);W=w.double()
    require(all(old[k]['target']==cur[k]['target']for k in A+AH),'same source evaluation target only')
    X=torch.stack([cur[s]['f']for s in A]);R=torch.stack([center(old[s]['s']-cur[s]['s'])for s in A])
    u,s,vh=torch.linalg.svd(X,full_matrices=False);lam=.01*s.square().mean();g=s/(s.square()+lam);LR=(vh.T*g)@u.T
    models={k:build(R,k)for k in KS}
    rng=torch.Generator().manual_seed(22711);rows=[]
    for sid in A+AH+B:
        z=cur[sid];reference=old[sid]['s']if sid in old else None
        for noise in ((0.,.001,.005,.01,.025)if sid in AH else (0.,)):
            f=perturb(z['f'],noise,rng)if noise else z['f'];base=f@W if noise else z['s'];c=f@LR;dense=base+c@R
            rr=[];chosen=None
            for k,model in models.items():
                s0,r=certified_score(base,c,model);err=float((s0-dense).abs().max())
                require(err<=r['tail_bound'],'actual omitted full score error within certified bound')
                if r['certified']:
                    require(r['winner']==int(dense.argmax()),'no false certified winner')
                    if chosen is None:chosen=k
                rr.append(dict(k=k,**r,actual_error=err,correct=r['winner']==z['target']))
            # source-scope contract is explicitly offline: unqualified B receives original exact stock vector
            scoped=base.clone() if sid in B else dense
            require(sid not in B or t_sha(scoped)==t_sha(base),'non-old source stock byte exact')
            rows.append(dict(source=sid,held=sid in AH,old=sid in old,noise=noise,dense=metrics(dense,z['target'],reference),stock=metrics(base,z['target'],reference),chosen=chosen,certs=rr,scoped_exact_B=sid in B))
    payload={str(k):LR.numel()*8+models[k]['values'].numel()*8+models[k]['ids'].numel()*8 for k in KS}
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],replayed_updates=len(ra)+len(rb),actual_first_score_pins=len(old)+len(cur),logical_fp64_payload=payload,rows=rows),initial
def main(out,root,data,assets):
    panels=[('HDC22_NATIVE_8921.json','orange-hdc166-source8921.tdr','HDC166_SOURCE_8921.json'),('HDC22_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json'),('HDC205_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json')]
    rows=[];cache={}
    for f,a,m in panels:
        x,init=run(root/f,data/a,root/m,assets,cache.get(a));cache[a]=init;rows.append(x);print(f,x['replayed_updates'],flush=True)
    out.write_text(json.dumps(dict(status='complete',runs=rows,no_native_return=True,first_scores_only=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('out','root','data','assets'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);main(a.out,a.root,a.data,a.assets)
