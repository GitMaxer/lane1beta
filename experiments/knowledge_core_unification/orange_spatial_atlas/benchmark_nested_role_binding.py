"""A21 actual canonical address extra bands, capacity vs exact source words."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit,rank
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc)
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)for src,sha in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    # Additional harmonics derived from same current canonical raw address,
    # never from 64D inferred identity. Literal bands order [8*8] per band.
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    canonical=h.encode(B,dtype=np.float64).reshape(-1,64)
    assert np.array_equal(H[:,:64],canonical)
    Z=H[:,::2]+1j*H[:,1::2];valid=np.all(abs(Z)>1e-12,axis=1)
    Z[valid]/=abs(Z[valid]);Z[~valid]=0
    bp=np.where(H>=0,1.,-1.).astype(np.float32);del H
    phase_table=RoleBinding.real(Z).astype(np.float32)
    perms=[[rng.permutation(64)for _ in range(3)]for _ in range(8)]
    binders={n:NestedBinding.seeded(seed+10000,n)for n in (1,4,8)}
    out={}
    for src,all_rows in corpus.items():
        rows=np.array([r for r in all_rows if np.all(valid[list(r)])],int);stats={}
        for size in (2,4,8,16):
            bank=[];target=[]
            for _ in range(32):
                t=rows[rng.choice(len(rows),size=size,replace=False)];i=int(rng.integers(size))
                if np.sum(np.all(t[:,:2]==t[i,:2],axis=1))!=1:continue
                bank.append((t,i));target.append(t[i,2])
            target=np.asarray(target,dtype=int);result={}
            for n in (1,4,8):
                P=[];M=[]
                for t,i in bank:
                    z=Z[t,:32*n];b=binders[n];C=b.bundle(z)
                    assert np.array_equal(C[:32],binders[1].bundle(z[...,:32]))
                    q=b.query(C,{0:z[i,0],1:z[i,1]},2)
                    assert np.array_equal(q[:32],binders[1].query(C[:32],{0:z[i,0,:32],1:z[i,1,:32]},2))
                    P.append(RoleBinding.real(q))
                    vals=[]
                    for k in range(n):
                        ps=perms[k];a=bp[t,k*64:(k+1)*64]
                        c=np.prod(np.stack([a[:,j,ps[j]]for j in range(3)]),axis=0).sum(0)
                        q=c*a[i,0,ps[0]]*a[i,1,ps[1]]
                        v=np.empty(64);v[ps[2]]=q;vals.append(v)
                    M.append(np.concatenate(vals))
                pt=unit(phase_table[:,:64*n]);bt=unit(bp[:,:64*n])
                result[str(64*n)]=dict(phase=rank(unit(np.asarray(P)),pt,target),bipolar=rank(unit(np.asarray(M)),bt,target),
                    point_fp32_bytes=64*n*4,exact_source_triplet_ids_bytes=size*3*4)
            stats[str(size)]=dict(banks=len(bank),widths=result)
        out[src]=dict(available=len(all_rows),valid=len(rows),sizes=stats)
    assert generation(enc)==pin
    return dict(seed=seed,vocab=len(B),valid_vocab=int(valid.sum()),corpora=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (8601,8602,8603):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:{n:[(w,v["phase"]["top1"],v["bipolar"]["top1"])for w,v in u["widths"].items()]for n,u in z["sizes"].items()}for s,z in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A21_RESULTS.json").write_text(json.dumps(dict(scope="actual BPE raw-address extra bands and observed UD relations, conditional source cleanup",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
