"""Warm actual archived score residual end-stage CPU timings, no end-to-end claim."""
from pathlib import Path
import argparse,json,hashlib,time,tempfile,statistics
import numpy as np
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from audit_score_anchor_residual import extract
from score_anchor_residual import center
from block_score_certificate import build,search
from fast_block_score_certificate import search_fast
from native_flat_scope import require,t_sha
def run(path,archive,manifest,assets,tmp):
    raw=path.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text())
    require(x['status']=='complete' and x['root_restored']and x['seed']==m['seed'],'complete source exact owner')
    e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
    try:w=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally:bundle.close()
    A=x['A'];AH=x['AH'];B=x['B_arms']['identity_context'];ra=replay(w,x['A_lessons']);old=extract(x['A_evaluations']['A6'],w,A+AH)
    rb=replay(w,B['lessons']);cur=extract(B['evaluations']['B3'],w,A+AH)
    X=torch.stack([cur[s]['f']for s in A]);R=torch.stack([center(old[s]['s']-cur[s]['s'])for s in A]);u,s,vh=torch.linalg.svd(X,full_matrices=False);lr=(vh.T*(s/(s.square()+.01*s.square().mean())))@u.T
    env=build(R,64);res=[]
    with tempfile.TemporaryDirectory(prefix='orange-hdc231-',dir=tmp)as d:
        f=Path(d)/'cols.bin';R.T.contiguous().numpy().tofile(f);mm=np.memmap(f,dtype=np.float64,mode='r',shape=(R.shape[1],R.shape[0]))
        # Warm the complete mapping explicitly; no cold-I/O claim.
        require(float(np.sum(mm))==float(np.sum(mm)),'warm mapping')
        tracked=[]
        def fetch(ix):
            tracked.extend(ix.tolist());return torch.from_numpy(np.array(mm[ix.numpy()],copy=True)).T.contiguous()
        for sid in A+AH:
            b=cur[sid]['s'];c=cur[sid]['f']@lr;dense=b+c@R;winner=int(dense.argmax())
            methods={'dense_resident':lambda:int((b+c@R).argmax()),
                     'sort_resident':lambda:search(b,c,env,lambda i:R[:,i]) ,
                     'topk_resident':lambda:search_fast(b,c,env,lambda i:R[:,i]),
                     'dense_mapped':lambda:int((b+c@torch.from_numpy(np.array(mm,copy=True)).T.contiguous()).argmax()),
                     'topk_mapped':lambda:search_fast(b,c,env,fetch)}
            def check(z):
                if isinstance(z,dict):require(z['certified']and z['winner']==winner,'exact certified winner')
                else:require(z==winner,'exact dense winner')
            for fn in methods.values():check(fn())
            timings={k:[]for k in methods};cols=None
            for i in range(9):
                keys=list(methods);keys=keys[i%len(keys):]+keys[:i%len(keys)]
                for k in keys:
                    tracked.clear();t=time.perf_counter_ns();z=methods[k]();timings[k].append((time.perf_counter_ns()-t)/1000);check(z)
                    if k=='topk_mapped':
                        ids=sorted(set(tracked));cols=dict(count=len(ids),payload_bytes=len(ids)*R.shape[0]*8,logical_pages=len({(j*R.shape[0]*8)//4096 for j in ids}),page_bytes=len({(j*R.shape[0]*8)//4096 for j in ids})*4096)
            res.append(dict(source=sid,train=sid in A,winner=winner,methods={k:dict(median_us=statistics.median(v),p90_us=float(np.quantile(v,.9)))for k,v in timings.items()},requested_columns=cols))
        del mm
    return dict(source=path.name,source_sha=hashlib.sha256(raw).hexdigest(),replayed_updates=len(ra)+len(rb),actual_first_score_pins=len(old)+len(cur),backing_bytes=R.numel()*8,fast_envelope_projection_bytes=lr.numel()*8+(env['min'].numel()+env['max'].numel())*8,rows=res)
def main(out,root,data,assets,tmp):
    panels=[('HDC22_NATIVE_8921.json','orange-hdc166-source8921.tdr','HDC166_SOURCE_8921.json'),('HDC22_NATIVE_9081.json','orange-hdc205-source9081.tdr','HDC205_SOURCE_9081.json')]
    rows=[run(root/f,data/a,root/m,assets,tmp)for f,a,m in panels]
    out.write_text(json.dumps(dict(status='complete',runs=rows,warm_only=True,no_native_return=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('out','root','data','assets','tmp'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);main(a.out,a.root,a.data,a.assets,a.tmp)
