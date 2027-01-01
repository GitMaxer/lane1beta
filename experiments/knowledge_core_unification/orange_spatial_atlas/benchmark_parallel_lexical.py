"""A44 actual multi-piece BPE lexical geometry + observed topology.

Parallel source identity from PUD alignment; FIT cross-language maps only.
UD token boundary convention (leading space per observed word), not
native speech. Fractional positional phase is a geometric transport,
not a new canonical SDR source identity.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from ziwago.core import harmonic_microzones as h
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from .benchmark_blue_hmt_roles import ASSETS,verify,unit
from .benchmark_parallel_topology import PINS,graphs,cca,transform,rank
from .benchmark_parallel_tour import tours,frames

def lex(path,pin,enc):
    verify(path,pin);out={};cache={}
    for block in path.read_text().split("\n\n"):
        label=None;seq=[];pieces=words=0
        for line in block.splitlines():
            if line.startswith("# sent_id = "):label=line[12:]
            r=line.split("\t")
            if len(r)!=10 or not r[0].isdigit():continue
            w=r[1];ids=tokenizer._bpe_encode_piece(" "+w,enc.vocab,enc.bpe_ranks,cache)
            if not ids:continue
            seq.extend(ids);words+=1;pieces+=len(ids)
        if seq:out[label]=(tuple(seq),pieces,words)
    return out

def code(seq,V,ordered):
    z=V[np.asarray(seq,int)]
    if not ordered:return unit(z.mean(0))
    p=z[:,::2]+1j*z[:,1::2]
    # Position is continuous, length-normalized. Fixed phases per module
    # and harmonic plane; fractional transport not claimed as integer SDR.
    t=np.arange(len(seq),dtype=float)/max(len(seq)-1,1)
    w=np.tile(np.asarray(h.FREQUENCIES),8)*np.repeat(np.arange(1,9),4)
    q=(p*np.exp(1j*2*np.pi*t[:,None]*w[None,:]/256)).mean(0)
    return unit(np.stack((q.real,q.imag),axis=-1).reshape(64))

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));V=unit(h.encode(tab.bins,dtype=np.float64).reshape(-1,64))
    paths={k:assets/("ud-pud"if k=="en"else "ud-parallel")/f"{k}_pud-ud-test.conllu"for k in PINS}
    data={k:graphs(p,PINS[k])for k,p in paths.items()};tour={k:tours(p,PINS[k])for k,p in paths.items()};text={k:lex(p,PINS[k],enc)for k,p in paths.items()}
    ids=sorted(set.intersection(*(set(d)for d in data.values()),*(set(d)for d in text.values())))
    ix=rng.permutation(len(ids));fit,cal,held=ix[:600],ix[600:800],ix[800:]
    allcodes={};stats={}
    for k in PINS:
        shape=frames(data[k],tour[k],ids,seed)["surface"]
        bag=np.stack([code(text[k][i][0],V,False)for i in ids]);order=np.stack([code(text[k][i][0],V,True)for i in ids])
        fusion=np.concatenate((unit(shape[:,:24]),unit(shape[:,24:48]),unit(order[:,:16])),axis=1)/np.sqrt(3)
        allcodes[k]=dict(topology=shape,bag=bag,ordered=order,fusion=fusion)
        stats[k]=dict(pieces=sum(text[k][i][1]for i in ids),words=sum(text[k][i][2]for i in ids))
    out={}
    for lang in ("de","fr","ja"):
        result={}
        for name,x in allcodes["en"].items():
            y=allcodes[lang][name];result[name]=rank(unit(x[held])@unit(y[held]).T)
            # Same 64D dense CCA control for all arms, FIT and CAL disjoint.
            opts=[]
            for ridge in (.05,.2,1.):
                m=cca(x[fit],y[fit],ridge,(64,));a,b=transform(x[cal],y[cal],m);opts.append((rank(a@b.T)["mrr"],ridge,m))
            _,r,m=max(opts,key=lambda z:z[0]);a,b=transform(x[held],y[held],m);result[name+"_aligned"]=dict(ridge=r,**rank(a@b.T))
        out[lang]=result
    assert generation(enc)==g0
    return dict(seed=seed,aligned=len(ids),held=len(held),source_tokenization=stats,results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10601,10602,10603):
        q=run(seed,a.assets);rows.append(q);print(seed,{k:{n:round(v["top1"],3)for n,v in z.items()}for k,z in q["results"].items()},flush=True)
        Path(__file__).with_name("A44_RESULTS.json").write_text(json.dumps(dict(scope="parallel actual multi-piece BPE source and topology, same64D cross-language alignment, not translation",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
