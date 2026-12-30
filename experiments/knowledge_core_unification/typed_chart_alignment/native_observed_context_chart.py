"""Observed source context chart on real Blue03M clause sensory responses.
Separate exact source witnesses and measured geometry, never infer authority
from matching a sensory vector. Fit wrapper0 only, wrapper1 duplicate feature
control, held wrapper2 new actual clause bytes. No external labels/answer IDs.
No independent unknown context cohort; this is a detached diagnostic only.
"""
import argparse,json,hashlib,gzip,base64
from pathlib import Path
import numpy as np
from native_partial_chart_v4 import load,need,decode
from native_source_role_operator_v2 import verify_source,get_authorities
MODES=("scope_only","event_geometry")
def subseq(hay,needle):
    return bool(needle) and any(tuple(hay[i:i+len(needle)])==tuple(needle)for i in range(len(hay)-len(needle)+1))
def rows(path,binding,pins):
    seen={}
    with gzip.open(path,"rt")as f:
        for ln in f:
            a=json.loads(ln)
            if a["stage"]=="start":
                dec={x["source_id"]:x for x in a["source_declaration"]};ct={x["source_id"]:x for x in a["context_declaration"]};cases={x["key"]:x for x in a["cases"]}
            elif a["stage"]=="panel" and a["tag"]=="post-A":
                d=dec[a["key"]];c=ct[a["key"]];r=d["requested_role"];o=next(x for x in d["occurrences"] if x["role"]==r)
                k=(d["template"],(r,c["literal"]),o["literal"]);need(k in pins and pins[k]["source"]==a["key"],"exact source")
                # The actual scoped source geometry reports exact BPE IDs from
                # reversible literal spans. Find only the native clause call
                # carrying the whole context sequence and no participant span.
                gg=[x["geometry"]for x in a["scoped"] if x["stage"]=="scoped_cleanup"];need(gg and all(x is not None for x in gg),"current source geometry")
                q=gg[0];need(all(x["context_ids"]==q["context_ids"] and x["span_ids"]==q["span_ids"]for x in gg),"consistent source span token receipts")
                ci=tuple(q["context_ids"]);sp=tuple(tuple(v)for v in q["span_ids"].values())
                candidates=[x for x in a["events"]if x["stage"]=="stimulus_vector" and x["caller"][0]=="compute_clause_attractor_poles" and subseq(x["ids"],ci) and not any(subseq(x["ids"],v)for v in sp)]
                need(len(candidates)==1,"actual context-only clause capture")
                e=candidates[0];v,h=decode(e["vector"],(64,));need(subseq(cases[a["key"]]["prompt_ids"],ci),"authenticated actual input context")
                seen[k]=dict(x=v,hash=h,source=a["key"],clause_ids=e["ids"],context_ids=ci,label=c["literal"])
    need(len(seen)==48,"exact source query roster")
    return seen
def fit_unique(rs):
    # Source labels are current externally witnessed context literals, not
    # desired output token IDs. Never treat duplicate features as evidence.
    labels=tuple(sorted({r["label"]for r in rs}));need(len(labels)==2,"two fixed observed contexts")
    p=[];count={}
    for l in labels:
        unique={r["hash"]:r for r in rs if r["label"]==l}
        p.append(np.mean([r["x"]for r in unique.values()],axis=0));count[l]=len(unique)
    P=np.stack([x/np.linalg.norm(x)for x in p]);G=P@P.T
    need(np.linalg.matrix_rank(G)==2,"context source geometry nonidentical")
    return labels,P,G,count
def observe(q,labels,P,G):
    z=q@P.T
    w=np.linalg.solve(G,z);reconstructed=w@P
    return dict(predicted=labels[int(np.argmax(z))],cosines=list(map(float,z)),dual=list(map(float,w)),residual_norm=float(np.linalg.norm(q-reconstructed)))
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("source",type=Path);p.add_argument("role_source",type=Path);p.add_argument("--raw",type=Path);a=p.parse_args()
    verify_source(a.source,a.role_source)
    report={};raw=[]
    for b in MODES:
        path=a.directory/(b+".jsonl.gz");d,pins,ch,names,anc=load(path,b);au,neg=get_authorities(path,pins,b);rs=rows(path,b,pins)
        fit=[r for k,r in rs.items()if k[0]==0]
        labels,P,G,count=fit_unique(fit);fith={r["hash"]for r in fit}
        summary={}
        for w in (0,1,2):
            queries=[r for k,r in rs.items()if k[0]==w]
            out=[]
            for q in queries:
                o=observe(q["x"],labels,P,G);z=dict(binding=b,wrapper=w,context=q["label"],source=q["source"],source_pin=q["hash"],clause_ids=q["clause_ids"],context_ids=q["context_ids"],exact_feature_replay=q["hash"]in fith,correct=o["predicted"]==q["label"],**o)
                need(au[[k for k in rs if rs[k]["source"]==q["source"]][0]]["key"]==q["source"],"independent exact source row proof")
                z["source_agreement_diagnostic"]=bool(z["correct"])
                z["contradictory_scope_refusal"]=bool(z["predicted"]!=next(l for l in labels if l!=q["label"]))
                out.append(z);raw.append(z)
            summary[str(w)]=dict(n=len(out),correct=sum(z["correct"]for z in out),exact_feature_replay=sum(z["exact_feature_replay"]for z in out),unique_feature=len({z["source_pin"]for z in out}),contradictory_scope_refusal=sum(z["contradictory_scope_refusal"]for z in out),observed={l:next(z for z in out if z["context"]==l)for l in labels})
        report[b]=dict(labels=labels,fit_unique=count,gram=G.tolist(),wrapper=summary,negative_source_withheld=neg,independent_unknown_context=False,execution_permitted=False)
    s=''.join(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'for z in raw)
    print("RAW",len(raw),hashlib.sha256(s.encode()).hexdigest(),len(s))
    if a.raw is not None:
        with a.raw.open("x")as f:f.write(s)
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
