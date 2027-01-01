"""A22 calibrated selective width on real annotated source, unknown pairs."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding
from .adaptive_role_read import choose_gate,admit

DEV="39239e0a60db3ae68f4b7036189f11b6692741d10ff8240dd91f74f2760d90f8"
WIDTHS=(64,256,512)

def queries(rows,size,n,rng):
    out=[]
    for _ in range(n):
        bank=rows[rng.choice(len(rows),size=size,replace=False)];i=int(rng.integers(size));pair=bank[i,:2]
        if np.sum(np.all(bank[:,:2]==pair,axis=1))!=1:continue
        out.append((bank,pair,int(bank[i,2])))
        # Choose actual source pair not recorded in this bank.
        for _try in range(50):
            ask=rows[int(rng.integers(len(rows)))][:2]
            if not np.any(np.all(bank[:,:2]==ask,axis=1)):
                out.append((bank,ask,-1));break
    return out

def assess(qs,Z,table,binder):
    C=[]
    for bank,pair,target in qs:
        z=Z[bank];c=binder.bundle(z);q=binder.query(c,{0:Z[pair[0]],1:Z[pair[1]]},2);C.append(RoleBinding.real(q))
    Q=np.asarray(C,dtype=np.float32);out={}
    target=np.array([v[2]for v in qs]);known=target>=0
    for w in WIDTHS:
        s=unit(Q[:,:w])@unit(table[:,:w]).T
        a=np.argmax(s,axis=1);top=s[np.arange(len(s)),a];second=np.partition(s,-2,axis=1)[:,-2]
        out[w]=(top,top-second,(a==target)&known,known)
    return out

def aggregate(rec,gates):
    known=rec[64][3];n=len(known);k=int(known.sum());u=n-k
    result={}
    for mode in ("adaptive","fixed512","always512"):
        issued=np.zeros(n,bool);correct=np.zeros(n,bool);widths=np.zeros(n,int);used=np.zeros(n,int)
        for i in range(n):
            for w in (WIDTHS if mode=="adaptive" else (512,)):
                used[i]+=w;s,m,c,_=rec[w]
                if mode=="always512"or admit(gates[w],s[i],m[i]):
                    issued[i]=True;correct[i]=c[i];widths[i]=w;break
        result[mode]=dict(known=k,unknown=u,issued_known=int((issued&known).sum()),correct=int(correct.sum()),false_known=int((issued&known&~correct).sum()),false_unknown=int((issued&~known).sum()),
            refused=int((~issued).sum()),issued_width={str(w):int((widths==w).sum())for w in WIDTHS},mean_independent_dot_coordinate_cost=float(used.mean()),mean_max_width=float(np.mean(np.where(widths>0,widths,512))))
    return result

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed)
    cal=triples(assets/"ud-ewt/en_ewt-ud-dev.conllu",DEV,enc);cal_set=set(cal)
    held={s:[t for t in triples(assets/f"ud-{s}"/f"en_{s}-ud-test.conllu",h,enc)if t not in cal_set]for s,h in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];valid=np.all(abs(Z)>1e-12,axis=1)
    Z[valid]/=abs(Z[valid]);Z[~valid]=0;del H
    table=RoleBinding.real(Z).astype(np.float32);b=NestedBinding.seeded(seed+20000,8)
    cal=np.array([r for r in cal if np.all(valid[list(r)])],int)
    out={}
    for size in (2,4,8,16):
        q=queries(cal,size,64,rng);r=assess(q,Z,table,b);gates={w:choose_gate(*r[w])for w in WIDTHS}
        results={}
        for src,rr in held.items():
            rr=np.array([z for z in rr if np.all(valid[list(z)])],int)
            h=queries(rr,size,48,rng);v=assess(h,Z,table,b);results[src]=aggregate(v,gates)
        out[str(size)]=dict(cal_rows=len(q),gates={str(w):vars(g)if g else None for w,g in gates.items()},held=results)
    return dict(seed=seed,cal_available=len(cal),vocab=len(B),sizes=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s in (8701,8702,8703):
        q=run(s,a.assets);rows.append(q);print(s,{n:{src:(r["adaptive"]["correct"],r["adaptive"]["false_known"],r["adaptive"]["false_unknown"])for src,r in z["held"].items()}for n,z in q["sizes"].items()},flush=True)
        Path(__file__).with_name("A22_RESULTS.json").write_text(json.dumps(dict(scope="real UD dev CAL, held source triples disjoint, unknown pairs not in banks; empirical confidence not source permission",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
