"""A41 actual dependency topology vs linear context, same factor chart.

UD source supplies head indices; no deprel/POS labels enter FIT.
At most four neighbor observations per occurrence (head, grandparent,
nearest child, nearest sibling). Not autonomous dependency parsing.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy import sparse
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .benchmark_context_geometry import TRAIN,counts,held_labels
from .factor_context_chart import ContextChart
from .benchmark_unseen_context_types import score
from .context_stability_metric import retrieval

def records(path,sha,enc):
    verify(path,sha);cache={};out=[]
    for block in path.read_text().split("\n\n"):
        sent=[]
        for line in block.splitlines():
            r=line.split("\t")
            if len(r)!=10 or not r[0].isdigit()or not r[6].isdigit():continue
            w=r[1].lower()
            if w not in cache:
                ids=tokenizer._bpe_encode_piece(" "+w,enc.vocab,enc.bpe_ranks,{})if w.isascii()and w.isalpha()else []
                cache[w]=int(ids[0])if len(ids)==1 else -1
            sent.append((int(r[0]),cache[w],r[3],int(r[6])))
        if sent:out.append(sent)
    return out

def linear(sents):return [[(t,p)for _,t,p,_ in s]for s in sents]

def graph_counts(sents,vocab,features=None):
    rows=[];cols=[]
    for s in sents:
        by={i:(t,head)for i,t,p,head in s};children={}
        for i,t,p,head in s:children.setdefault(head,[]).append(i)
        for i,t,p,head in s:
            if t<0:continue
            up=by.get(head,(-1,-1))[1]
            child=min((j for j in children.get(i,[])if by[j][0]>=0),key=lambda j:(abs(j-i),j),default=-1)
            sibling=min((j for j in children.get(head,[])if j!=i and by[j][0]>=0),key=lambda j:(abs(j-i),j),default=-1)if head>0 else -1
            for k,j in enumerate((head,up,child,sibling)):
                z=by.get(j,(-1,-1))[0]
                if z>=0:rows.append(t);cols.append(k*vocab+z)
    X=sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(vocab,4*vocab)).tocsr()
    if features is None:features=np.flatnonzero(np.asarray(X.sum(0)).ravel())
    return X[:,features],features

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=records(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc)
    L,lf=counts(linear(fit),v);G,gf=graph_counts(fit,v);eligible=np.flatnonzero((np.asarray(L.sum(1)).ravel()>=8)&(np.asarray(G.sum(1)).ravel()>=8))
    unseen=rng.choice(eligible,len(eligible)//4,replace=False);known=np.setdiff1d(eligible,unseen)
    charts=[ContextChart.fit(X[known],f,v,seed=seed)for X,f in ((L,lf),(G,gf))]
    refs=[c.encode(X)for c,X in zip(charts,(L,G))];out={}
    for src,sha in UD.items():
        ss=records(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc);first=ss[:len(ss)//2];second=ss[len(ss)//2:]
        a=[charts[0].encode(counts(linear(first),v,lf)[0]),charts[1].encode(graph_counts(first,v,gf)[0])]
        b=[charts[0].encode(counts(linear(second),v,lf)[0]),charts[1].encode(graph_counts(second,v,gf)[0])]
        masks=[]
        for x,y in zip(a,b):
            ok=(x.mass[0]>=2)&(x.mass[1]>=2)&(y.mass[0]>=2)&(y.mass[1]>=2)
            for m in x.observed+y.observed:ok&=m
            masks.append(ok)
        ids=unseen[masks[0][unseen]&masks[1][unseen]];lab=held_labels(linear(second),set(map(int,eligible)))
        labelled=np.asarray(sorted(i for i in ids if i in lab),int)
        ref_ids=np.asarray(sorted(i for i in known if i in lab and all(m[i]for c in refs for m in c.observed)),int)
        result={}
        for j,name in enumerate(("linear","graph")):
            result[name]=dict(repeat_top1=retrieval(a[j].values[ids],b[j].values[ids]),eligible=int(np.sum(masks[j][unseen])),
                 pos=score(refs[j].values,a[j].values,ref_ids,labelled,lab)if len(labelled)and len(ref_ids)else None)
        out[src]=dict(joint_n=len(ids),labelled=len(labelled),metrics=result)
    return dict(seed=seed,fit_known=len(known),withheld=len(unseen),linear_observations=int(L.sum()),graph_observations=int(G.sum()),results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10401,10402,10403):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:(z["joint_n"],{k:round(v["repeat_top1"],3)for k,v in z["metrics"].items()})for s,z in q["results"].items()},flush=True)
        Path(__file__).with_name("A41_RESULTS.json").write_text(json.dumps(dict(scope="real UD supplied dependency topology vs linear neighbors, equal factor width and max four observations",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
