"""A24 equal relative perturbation of actual known role cues.

Store exact observed relation codes. Add identical ambient perturbation to
raw HMT coordinates of the two supplied known roles before phase or
bipolar conversion. Widths 64/256/512 use the same noise prefix rescaled
to the same L2 ratio. No source authorization or trained language.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit,rank
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding

LEVELS=(0.,.05,.15,.30)

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc)
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",h,enc)for src,h in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];valid=np.all(abs(Z)>1e-12,axis=1)
    Z[valid]/=abs(Z[valid]);Z[~valid]=0
    bp=np.where(H>=0,1.,-1.).astype(np.float32)
    table=RoleBinding.real(Z).astype(np.float32);perms=[[rng.permutation(64)for _ in range(3)]for _ in range(8)]
    binders={n:NestedBinding.seeded(seed+20000,n)for n in (1,4,8)}
    out={}
    for src,all_rows in corpus.items():
        rows=np.array([r for r in all_rows if np.all(valid[list(r)])],int);stats={}
        for size in (2,8):
            bank=[];target=[]
            for _ in range(24):
                t=rows[rng.choice(len(rows),size=size,replace=False)];i=int(rng.integers(size))
                if np.sum(np.all(t[:,:2]==t[i,:2],axis=1))!=1:continue
                bank.append((t,i,rng.normal(size=(2,512))));target.append(t[i,2])
            target=np.asarray(target,dtype=int);result={}
            for n in (1,4,8):
                w=n*64;P={str(l):[]for l in LEVELS};M={str(l):[]for l in LEVELS}
                for t,i,noise in bank:
                    z=Z[t,:32*n];b=binders[n];C=b.bundle(z)
                    vals=[]
                    for k in range(n):
                        ps=perms[k];a=bp[t,k*64:(k+1)*64];vals.append(np.prod(np.stack([a[:,j,ps[j]]for j in range(3)]),axis=0).sum(0))
                    raw=H[t[i,:2],:w];e=noise[:,:w];e=e/np.linalg.norm(e,axis=1,keepdims=True)*np.linalg.norm(raw,axis=1,keepdims=True)
                    for level in LEVELS:
                        x=raw+level*e;zz=x[:,::2]+1j*x[:,1::2]
                        assert np.all(abs(zz)>1e-12)
                        zz/=abs(zz);q=b.query(C,{0:zz[0],1:zz[1]},2)
                        P[str(level)].append(RoleBinding.real(q))
                        xx=np.where(x>=0,1.,-1.);u=[]
                        for k in range(n):
                            ps=perms[k];a=xx[:,k*64:(k+1)*64];v=vals[k]*a[0,ps[0]]*a[1,ps[1]]
                            y=np.empty(64);y[ps[2]]=v;u.append(y)
                        M[str(level)].append(np.concatenate(u))
                pt=unit(table[:,:w]);bt=unit(bp[:,:w])
                result[str(w)]={str(l):dict(phase=rank(unit(np.asarray(P[str(l)])),pt,target),bipolar=rank(unit(np.asarray(M[str(l)])),bt,target))for l in LEVELS}
            stats[str(size)]=dict(banks=len(bank),widths=result)
        out[src]=stats
    assert generation(enc)==pin
    return dict(seed=seed,vocab=len(B),valid_vocab=int(valid.sum()),corpora=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (8901,8902,8903):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:{n:{w:[(l,v["phase"]["top1"],v["bipolar"]["top1"])for l,v in z.items()]for w,z in u["widths"].items()}for n,u in c.items()}for s,c in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A24_RESULTS.json").write_text(json.dumps(dict(scope="actual BPE source role input perturbations; equal relative L2 noise; detached",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
