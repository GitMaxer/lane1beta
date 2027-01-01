"""A19: exact Blue C ingress vs HMT and local/bridge 64D, same real SDR rows.

UD supplies role annotation; no learning of grammar or output generation.
Full native GPT2 vocabulary competition, canonical source address aliases
retained. Source table is detached; no Flat ticks.
"""
import argparse,json,importlib.util,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from ziwago.core import harmonic_microzones as h
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation

ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
UD={"ewt":"fa024f43dc5da3c5ac02563bc9bd0e974f46cbb1560823976a8f342a37dc494a",
    "gum":"cd96a285e7339f401f4803dd0f4f61109c51692e3ef6f9186a1f977544080b69",
    "pud":"c80584f2bc2b31d5bada78a1136f9feec7ac49e5e18898db02dea434b5b8f0aa"}
BLUE_SHA="27e715f1a417bd7470c7cb709f1e3d56f4b2a440d2df339d37dcb430366bf878"

def verify(p,s):
    if sha256(p.read_bytes()).hexdigest()!=s:raise ValueError("asset pin mismatch")
def blue_module(p):
    verify(p,BLUE_SHA);spec=importlib.util.spec_from_file_location("blue_geometry_pinned",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def triples(path,sha,enc):
    verify(path,sha);rows=set()
    for block in path.read_text().split("\n\n"):
        words={}
        for line in block.splitlines():
            r=line.split("\t")
            if len(r)==10 and r[0].isdigit():words[int(r[0])]=r
        for root,r in words.items():
            if r[3]!="VERB":continue
            children=[x for x in words.values()if x[6]==str(root)]
            ss=[x for x in children if x[7]=="nsubj"];oo=[x for x in children if x[7]=="obj"]
            if len(ss)!=1 or len(oo)!=1:continue
            forms=[ss[0][1].lower(),r[1].lower(),oo[0][1].lower()]
            if any(not x.isascii()or not x.isalpha()for x in forms):continue
            ids=[tokenizer._bpe_encode_piece(" "+x,enc.vocab,enc.bpe_ranks,{})for x in forms]
            if any(len(x)!=1 for x in ids):continue
            t=tuple(int(x[0])for x in ids)
            if len(set(t))==3:rows.add(t)
    return sorted(rows)

def rank(q,table,target):
    q=np.asarray(q,dtype=np.float32);table=np.asarray(table,dtype=np.float32)
    s=q@table.T;own=s[np.arange(len(s)),target];gt=(s>own[:,None]+1e-6).sum(-1);tie=(abs(s-own[:,None])<=1e-6).sum(-1)
    return dict(count=len(q),top1=int(np.sum((gt==0)&(tie==1))),top5=int(np.sum(gt<5)),ties=int(np.sum(tie>1)),mean_rank=float(np.mean(gt+1)))

def phase_view(V,d,shift):
    return h.rotate(V.reshape(-1,8,8),np.full(8,shift,dtype=np.int64)).reshape(-1,64)[:,d]

def run(seed,assets,blue):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc);rngpin=torch.random.get_rng_state().clone()
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)for src,sha in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    assert len(B)==enc.vocab_size and generation(enc)==pin and torch.equal(rngpin,torch.random.get_rng_state())
    sample=rng.choice(len(B),256,replace=False);assert np.array_equal(enc.compile_harmonic_microzones(list(map(int,sample))).bins,B[sample])
    V=unit(h.encode(B,dtype=np.float64).reshape(-1,64));geo=blue.Geometry(seed+10000)
    # Fixed local harmonic slots, selected plane pairs only. All three
    # roles have same access to full source canonical address before C.
    perm=rng.permutation(32);picks=[np.sort(perm[:12]),np.sort(perm[12:24]),np.sort(perm[24:])]
    # Alternative hybrid 3*16 local +16 joint role phase bridge, same C64.
    hybrid=[np.sort(perm[i*8:(i+1)*8])for i in range(3)];bridge=np.sort(perm[24:])
    idx=lambda planes:np.ravel(np.column_stack((2*planes,2*planes+1)))
    local_table=[unit(V[:,idx(p)])for p in picks]
    hy_table=[unit(V[:,idx(p)])for p in hybrid];d=idx(bridge)
    # Forward phase bases for joint retrieval; role-specific shifts already
    # used by Blue embedded. No target role labels used to fit transforms.
    bridge_table=[unit(phase_view(V,d,s))for s in (0,67,139)]
    blue_table=[unit(V@p)for p in geo.proj]
    out={}
    for src,all_rows in corpus.items():
        chosen=[all_rows[i]for i in rng.choice(len(all_rows),min(96,len(all_rows)),replace=False)]
        t=np.asarray(chosen,dtype=int);a=V[t]
        modes={};protect={};swapped={}
        for mode in ("embedded","external","factorized","local","hybrid"):
            if mode in blue.ARMS:
                C=np.stack([geo.frame(x,mode).h for x in a])
                S=np.stack([geo.frame(x[[2,1,0]],mode).h for x in a])
            elif mode=="local":
                C=np.concatenate([q[t[:,j]]/np.sqrt(3)for j,q in enumerate(local_table)],axis=1)
                ts=t[:,[2,1,0]];S=np.concatenate([q[ts[:,j]]/np.sqrt(3)for j,q in enumerate(local_table)],axis=1)
            else:
                def make(ids):
                    local=[q[ids[:,j]]*.5 for j,q in enumerate(hy_table)]
                    joint=unit(sum(q[ids[:,j]]for j,q in enumerate(bridge_table)))*.5
                    return np.concatenate(local+[joint],axis=1)
                C=make(t);S=make(t[:,[2,1,0]])
            assert C.shape==(len(t),64)
            swapped[mode]=int(np.sum(np.linalg.norm(C-S,axis=1)>1e-12))
            protect[mode]=int(np.sum(C.view("uint64")==S.view("uint64")))
            result=[]
            for j in range(3):
                if mode=="factorized":q=unit(C[:,sum(blue.SLOTS[:j]):sum(blue.SLOTS[:j+1])]);table=blue_table[j]
                elif mode=="embedded":q=unit(h.rotate(C.reshape(-1,8,8),-geo.shifts[j]).reshape(-1,64));table=V
                elif mode=="external":
                    q=np.empty_like(C);q[:,geo.perm[j]]=C*geo.sign[j];q=unit(q);table=V
                elif mode=="local":
                    widths=(24,24,16);q=unit(C[:,sum(widths[:j]):sum(widths[:j+1])]);table=local_table[j]
                else:
                    # Equal fixed additive cleanup scores from local and bridge.
                    # concatenated weighted vectors implement the same dot.
                    q=np.concatenate((unit(C[:,j*16:(j+1)*16])*.8,unit(C[:,48:])*.2),axis=1)
                    table=np.concatenate((hy_table[j],bridge_table[j]),axis=1)
                result.append(rank(q,table,t[:,j]))
            modes[mode]=result
        out[src]=dict(available=len(all_rows),chosen=len(t),source_sha=sha256(t.astype("<u4").tobytes()).hexdigest(),modes=modes,swap_separated=swapped,swap_unchanged_coordinates=protect)
    assert generation(enc)==pin
    return dict(seed=seed,vocab=len(B),spotcheck=len(sample),corpora=out,source_state_unchanged=True,local_plane_metadata_bytes=sum(x.nbytes for x in picks),hybrid_plane_metadata_bytes=sum(x.nbytes for x in hybrid)+bridge.nbytes,blue_projection_fp64_bytes=sum(p.nbytes for p in geo.proj))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--blue",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=blue_module(a.blue);rows=[]
    for seed in (8401,8402,8403):
        q=run(seed,a.assets,m);rows.append(q);print(seed,{s:{mode:sum(r["top1"]for r in rr)for mode,rr in z["modes"].items()}for s,z in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A19_RESULTS.json").write_text(json.dumps(dict(scope="real UD supplied SVO roles, actual native BPE canonical SDR, Blue C exact ingress, no physical ticks",blue_sha=BLUE_SHA,corpus_sha=UD,rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
