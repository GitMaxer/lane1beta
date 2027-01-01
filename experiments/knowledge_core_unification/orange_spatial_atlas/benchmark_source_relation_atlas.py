"""A26 measured source tuples: current source gate is separate from cleanup.

Real observed UD roles and actual canonical BPE source, no learned syntax,
native speech, or target masking. Each geometry arm ranks once, proof
only vetoes. Exact source lookup is better when identity already known.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding
from .source_relation_atlas import PhaseSource,Fact,SourceRelationAtlas

def pin(x):return sha256(repr(x).encode()).hexdigest()

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",h,enc)for src,h in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];m=abs(Z);assert np.all(m>1e-12);Z/=m;del H,m
    phase_source=PhaseSource(Z,pin(g0));del Z
    binder=NestedBinding.seeded(seed+20000,8)
    T=RoleBinding.real(phase_source.table).astype(np.float32);tables={w:unit(T[:,:w])for w in (64,256,512)};del T
    out={}
    for src,all_rows in corpus.items():
        rows=np.asarray(all_rows,int);stats={}
        # Real distinct observed objects for a single known pair.
        groups={}
        for t in all_rows:groups.setdefault(t[:2],set()).add(t[2])
        conflict=[(k,sorted(v))for k,v in groups.items()if len(v)>1]
        for size in (8,16):
            bank=[];target=[];query={w:[]for w in (64,256,512)};permits=[];leases=[]
            counters={k:0 for k in ("updates","tree_nodes","exact_rebuild","unknown_refused","conflict_refused","stale_refused","retired_refused","independent_exact")}
            control=SourceRelationAtlas(phase_source,binder,16);cl=control.lease
            cl,_=control.revise(cl,0,Fact("control",src,pin((seed,src,"control")),tuple(map(int,rows[0]))));cv=control.geometry(cl)
            for i in range(24):
                t=rows[rng.choice(len(rows),size=size,replace=False)];j=int(rng.integers(size));known=t[j,:2]
                if np.sum(np.all(t[:,:2]==known,axis=1))!=1:continue
                a=SourceRelationAtlas(phase_source,binder,16);l=a.lease
                for k,v in enumerate(t):
                    l,r=a.revise(l,k,Fact(str(k),src,pin((seed,src,size,i,k,tuple(v))),tuple(map(int,v))))
                    counters["updates"]+=1;counters["tree_nodes"]+=r.updated_nodes
                assert a.verify_rebuild(l);counters["exact_rebuild"]+=1
                bank.append(a);target.append(int(t[j,2]));leases.append(l);pp=[]
                for w in (64,256,512):
                    q,p=a.request(l,{0:int(known[0]),1:int(known[1])},2)
                    query[w].append(RoleBinding.real(q)[:w]);pp.append(p)
                permits.append(pp)
                absent=next(v[:2]for v in rows if not np.any(np.all(t[:,:2]==v[:2],axis=1)))
                try:a.request(l,{0:int(absent[0]),1:int(absent[1])},2)
                except ValueError:counters["unknown_refused"]+=1
                else:raise AssertionError("unknown accepted")
            result={};tt=np.asarray(target,dtype=int)
            for j,w in enumerate((64,256,512)):
                score=unit(np.asarray(query[w],dtype=np.float32))@tables[w].T
                win=score.argmax(1);top=score[np.arange(len(score)),win];ties=(abs(score-top[:,None])<=1e-6).sum(1)
                accepted=correct=wrong=0
                for i,(a,p) in enumerate(zip(bank,permits)):
                    c=int(win[i])
                    if ties[i]!=1:
                        # Do not qualify a nonunique geometric candidate.
                        continue
                    ok=a.check_candidate(p[j],c);accepted+=int(ok);correct+=int(c==tt[i]);wrong+=int(ok and c!=tt[i])
                assert wrong==0
                result[str(w)]=dict(count=len(tt),unique_correct=correct,qualified=accepted,wrong_qualified=wrong)
            for i,a in enumerate(bank):
                l=leases[i];o=bank[i]._slots[0] # benchmark-only fixture source record, never rank
                q,pending=a.request(l,{0:int(o.roles[0]),1:int(o.roles[1])},2) if sum(1 for f in a._slots if f is not None and f.roles[:2]==o.roles[:2])==1 else (None,None)
                alt=tuple(map(int,rows[int(rng.integers(len(rows)))]))
                n,r=a.revise(l,0,Fact(o.identity,src,pin((seed,src,size,i,"replacement",alt)),alt))
                counters["updates"]+=1;counters["tree_nodes"]+=r.updated_nodes
                assert a.verify_rebuild(n);counters["exact_rebuild"]+=1
                try:a.geometry(l)
                except ValueError:counters["stale_refused"]+=1
                else:raise AssertionError("stale bank")
                if pending is not None:
                    try:a.check_candidate(pending,o.roles[2])
                    except ValueError:counters["stale_refused"]+=1
                    else:raise AssertionError("stale proof")
                try:a.revise(n,0,o)
                except ValueError:counters["retired_refused"]+=1
                else:raise AssertionError("old witness")
                assert np.array_equal(control.geometry(cl),cv);counters["independent_exact"]+=512
            # Actual conflicting roles in source, context not supplied.
            for k,vals in conflict[:16]:
                a=SourceRelationAtlas(phase_source,binder,2);l=a.lease
                for j,v in enumerate(vals[:2]):l,_=a.revise(l,j,Fact(str(j),src,pin((seed,src,k,j,v)),(*k,v)))
                try:a.request(l,{0:k[0],1:k[1]},2)
                except ValueError:counters["conflict_refused"]+=1
                else:raise AssertionError("conflicting object accepted")
            stats[str(size)]=dict(benchmarks=counters,widths=result,source_conflicting_pairs=len(conflict))
        out[src]=stats
    assert generation(enc)==g0
    return dict(seed=seed,vocab=len(B),corpora=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (9001,9002,9003):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:{n:{w:v["qualified"]for w,v in z["widths"].items()}for n,z in c.items()}for s,c in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A26_RESULTS.json").write_text(json.dumps(dict(scope="actual BPE/UD observed fact source proof and exact local tree; no native, target mask or semantic acquisition",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
