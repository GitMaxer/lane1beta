"""A46 source-matched HMT→native cortical input projection, detached.
Do not identify HMT shape64 with native cortex cue or post-CA3 state.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode,FREQ
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .benchmark_context_geometry import TRAIN,sentences

def metric(p,y):
    return dict(relative=float(np.linalg.norm(p-y)/np.linalg.norm(y)),cosine=float(np.mean(np.sum(unit(p)*unit(y),axis=1))),
                held_cue_top1=float(np.mean((unit(p)@unit(y).T).argmax(1)==np.arange(len(y)))))

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    ids=set(t for s in sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc)for t,p in s if t>=0)
    for src,sha in UD.items():ids.update(t for s in sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)for t,p in s if t>=0)
    selected=list(map(int,rng.permutation(sorted(ids))[:1792]));f,c,h=slice(0,1024),slice(1024,1280),slice(1280,1792)
    tab,_=HMTPrefixComposer(enc).compile(tuple(selected));B=tab.bins
    Y=enc.compile_cortical_table(selected).detach().cpu().contiguous().numpy()
    W=enc.w_proj.detach().cpu();re=[]
    for z in B:
        i=torch.tensor((z.astype(np.int64)+np.arange(8)[:,None]*256).ravel(),dtype=torch.long)
        re.append(W[:,i].sum(dim=-1))
    exact=torch.stack(re).numpy();assert np.array_equal(exact,Y)
    sample=rng.choice(len(selected),32,replace=False);actual=torch.stack([enc.project_token_to_cortex(selected[i])for i in sample]).detach().numpy()
    assert np.array_equal(actual,Y[sample])
    w=W.numpy().astype(float).reshape(64,8,256)
    dc=(w.sum(2)*5/256).sum(1)
    rows=[]
    for planes in (4,16,32):
        C=encode(B,planes).reshape(len(B),-1)
        theta=2*np.pi*(np.arange(256)[:,None]*np.asarray(FREQ[:planes])[None,:]%256)/256
        basis=np.stack((np.cos(theta),np.sin(theta)),axis=-1).reshape(256,2*planes)*np.sqrt(2/256)
        M=np.concatenate([w[:,j]@basis for j in range(8)],axis=1)
        analytic=C@M.T+dc
        xm=C[f].mean(0);ym=Y[f].mean(0);x=C[f]-xm;t=Y[f]-ym
        opts=[]
        for lam in (.001,.01,.1,1.):
            a=np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@t);p=(C[c]-xm)@a+ym
            opts.append((float(np.mean((p-Y[c])**2)),a,lam))
        _,a,lam=min(opts,key=lambda z:z[0]);pred=(C[h]-xm)@a+ym
        rows.append(dict(width=C.shape[1],analytic=metric(analytic[h],Y[h]),ridge=metric(pred,Y[h]),ridge_lambda=lam,
             raw_exact=metric(exact[h],Y[h]),adapter_fp32_bytes=int((a.size+xm.size+ym.size)*4)))
    assert generation(enc)==g0
    return dict(seed=seed,observed_types=len(ids),fit=1024,cal=256,held=512,exact_source_rows=len(selected),native_spotcheck=32,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10701,10702,10703):
        q=run(seed,a.assets);rows.append(q);print(seed,q["rows"],flush=True)
        Path(__file__).with_name("A46_RESULTS.json").write_text(json.dumps(dict(scope="actual BPE native cortical input projection, detached source row compare, not CA3 or physical ticks",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
