"""Actual archived quantized score-anchor certificate, no native output."""
from pathlib import Path
import argparse,json,hashlib
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract,perturb,metrics
from score_anchor_residual import center
from quantized_spectral_residual import build,decode,evaluate,MODES
from native_flat_scope import require,t_sha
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
    X=torch.stack([cur[s]['f']for s in A]);R=torch.stack([center(old[s]['s']-cur[s]['s'])for s in A]);u,s,vh=torch.linalg.svd(X,full_matrices=False);lam=.01*s.square().mean();LR=vh.T*(s/(s.square()+lam));C=u.T@R
    models={mode:build(C,mode)for mode in MODES};decoded={m:decode(v)for m,v in models.items()}
    rng=torch.Generator().manual_seed(22711);rows=[]
    for sid in A+AH+B:
        z=cur[sid]
        for noise in ((0.,.001,.005,.01,.025)if sid in AH else (0.,)):
            f=perturb(z['f'],noise,rng)if noise else z['f'];base=f@W if noise else z['s'];h=f@LR;dense=base+h@C;out={}
            for mode,model in models.items():
                q,err,r=evaluate(base,h,model,decoded[mode]);diff=(q-dense).abs();require(bool((diff<=err).all()),'actual quantization plus truncation bound')
                if r['certified']:require(r['winner']==int(dense.argmax()),'no false certified quantized winner')
                out[mode]=dict(**r,actual_max_error=float(diff.max()),correct=r['winner']==z['target'])
            rows.append(dict(source=sid,held=sid in AH,old=sid in old,noise=noise,dense_correct=int(dense.argmax())==z['target'],modes=out))
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],replayed_updates=len(ra)+len(rb),actual_first_score_pins=len(old)+len(cur),logical_payload={m:LR.numel()*8+v['bytes']for m,v in models.items()},rows=rows),initial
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
