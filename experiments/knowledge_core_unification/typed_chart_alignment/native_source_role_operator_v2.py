"""Exact source-law operator replay on actual archived Blue03M query vectors.
No map fit, no target IDs, no W, no live source modifications. Actual native
authorities are validated separately from geometry; output is a diagnostic
proposal only, never an authorization to issue or execute another query.
"""
import argparse,json,hashlib,gzip
from pathlib import Path
import numpy as np
from native_partial_chart_v4 import load,need,unit
SOURCE="d13249cf9af84207f3bf7fa38474be173320d6d933abb03dc301dd7c980e1563"
ROLE_SOURCE="500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd"
MODES=("scope_only","event_geometry")
ROLES=("giver","receiver")
CT=("north","south")
def verify_source(p,q):
    for path,pin in ((p,SOURCE),(q,ROLE_SOURCE)):
        need(hashlib.sha256(path.read_bytes()).hexdigest()==pin,"exact archived source law")
def j(v,inv=False):
    a=np.empty_like(v);sign=-1 if inv else 1
    a[0::2]=-sign*v[1::2];a[1::2]=sign*v[0::2];return a
def transform(x,source,dest,binding,opposite=False,role_neutral=False):
    need(x.shape==(64,)and np.isfinite(x).all() and source[0]in ROLES and dest[0]in ROLES and source[1]in CT and dest[1]in CT and binding in MODES,"exact chart geometry")
    y=x.copy();r=ROLES.index(source[0]);s=ROLES.index(dest[0])
    if source[1]!=dest[1] and binding=="event_geometry":
        inv=(source[1]=="south") ^ opposite
        y[24*r:24*r+24]=j(y[24*r:24*r+24],inv)
    if r!=s and not role_neutral:
        y[:48]=np.concatenate((y[24:48].copy(),y[:24].copy()))
    need(abs(np.linalg.norm(y)-np.linalg.norm(x))<1e-10,"exact orthogonal source transform")
    return y
def canonical(x,chart,binding):
    z=transform(x,chart,("giver","north"),binding)
    return unit(z[:24])
def get_authorities(path,pins,binding):
    posts={};checks={};negative=[]
    with gzip.open(path,"rt")as f:
        for ln in f:
            a=json.loads(ln)
            if a["stage"]=="start":
                dec={x["source_id"]:x for x in a["source_declaration"]};ct={x["source_id"]:x for x in a["context_declaration"]};cases={x["key"]:x for x in a["cases"]}
            elif a["stage"]=="authority_check":checks[a["key"]]=a
            elif a["stage"]=="panel":
                sel=[v for v in a["scoped"] if v["stage"]=="scoped_selected_row" and v["authority"]]
                if a["tag"] in ("negative","context-revoked"):
                    need(not sel,"no independent source authority")
                    negative.append(a["key"])
                if a["tag"]!="post-A":continue
                k=a["key"];d=dec[k];c=ct[k];r=d["requested_role"];oc=[v for v in d["occurrences"] if v["role"]==r]
                need(len(oc)==len(sel)==1 and sel[0]["source"]==k,"one actual scoped source row")
                g=[v["geometry"] for v in a["scoped"]if v["stage"]=="scoped_cleanup"]
                if binding in MODES:
                    need(g and all(q is not None and q["binding"]==binding and q["role"]==r and q["source_ids"]==cases[k]["prompt_ids"] and q["event_scope"].endswith(":"+c["literal"]) and abs(q["actual_anchor_cosine"]-np.cos(.0625))<2e-6 for q in g),"actual source law receipt")
                item=(d["template"],(r,c["literal"]),oc[0]["literal"]);need(item in pins and pins[item]["source"]==k,"exact historical source join")
                posts[item]=dict(key=k,row=sel[0]["row"],read_pin=pins[item]["tensors"]["read"],selected_sha=sel[0]["selected_sha"])
    need(len(posts)==48 and len(negative)==4 and len(checks)==48,"all source authority joins")
    for x in posts.values():
        e=checks[x["key"]];need(e["eligible"]==e["selected"]==[x["row"]] and all(row==x["row"]for row in e["apical"]),"exact actual eligible/selected row")
    return posts,negative
def classify(z,proto,k):
    s=proto@z
    return bool(s[k]>np.max(np.delete(s,k))),float(s[k])
def experiment(path,binding):
    d,pins,ch,names,anc=load(path,binding);au,neg=get_authorities(path,pins,binding)
    raw=[]
    for st in ("decoder_q","presented"):
        for a in ch:
            for b in ch:
                if a==b:continue
                proto=np.stack([d[0,b,n][st] for n in names])
                for i,n in enumerate(names):
                    k=(2,a,n);l=(2,b,n);x=d[k][st];target=d[l][st]
                    true=transform(x,a,b,binding);wrong=transform(x,a,b,binding,opposite=True,role_neutral=True)
                    r,rc=classify(x,proto,i);p,pc=classify(true,proto,i);s,sc=classify(wrong,proto,i)
                    raw.append(dict(binding=binding,stage=st,source=a,destination=b,name=n,source_row=au[k]["row"],destination_row=au[l]["row"],raw_correct=r,law_correct=p,sham_correct=s,raw_pair_cos=float(x@target),law_pair_cos=float(true@target),sham_pair_cos=float(wrong@target),canonical_cos=float(canonical(x,a,binding)@canonical(target,b,binding))))
    return raw,neg
def tests():
    rng=np.random.default_rng(4519);x=unit(rng.normal(size=64))
    ch=[(r,c) for r in ROLES for c in CT]
    for a in ch:
        for b in ch:
            for m in MODES:
                y=transform(x,a,b,m)
                need(np.array_equal(transform(y,b,a,m),x),"exact inverse block law")
                for c in ch:
                    need(np.array_equal(transform(y,b,c,m),transform(x,a,c,m)),"exact composition")
    need(np.array_equal(j(j(x[:24])), -x[:24]),"J square")
    return 3
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("source",type=Path);p.add_argument("role_source",type=Path);p.add_argument("--raw",type=Path);a=p.parse_args()
    verify_source(a.source,a.role_source)
    print("controls",tests())
    raw=[];neg={}
    for b in MODES:
        r,n=experiment(a.directory/(b+".jsonl.gz"),b);raw.extend(r);neg[b]=n
    s=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'for r in raw)
    print("RAW",len(raw),hashlib.sha256(s.encode()).hexdigest(),len(s))
    if a.raw is not None:
        with a.raw.open("x")as f:f.write(s)
    out={}
    for b in MODES:
        out[b]={}
        for st in ("decoder_q","presented"):
            rs=[r for r in raw if r["binding"]==b and r["stage"]==st]
            out[b][st]={}
            for cat,f in (("all",lambda r:True),("context",lambda r:r["source"][0]==r["destination"][0]),("role",lambda r:r["source"][1]==r["destination"][1]),("both",lambda r:r["source"][0]!=r["destination"][0]and r["source"][1]!=r["destination"][1])):
                group=[r for r in rs if f(r)]
                out[b][st][cat]=dict(n=len(group),raw=sum(r["raw_correct"]for r in group),law=sum(r["law_correct"]for r in group),sham=sum(r["sham_correct"]for r in group),raw_cos=float(np.mean([r["raw_pair_cos"]for r in group])),law_cos=float(np.mean([r["law_pair_cos"]for r in group])),law_min=float(np.min([r["law_pair_cos"]for r in group])),sham_cos=float(np.mean([r["sham_pair_cos"]for r in group])),canonical_cos=float(np.mean([r["canonical_cos"]for r in group])))
    print(json.dumps(dict(metrics=out,negative_withheld=neg,execution_permitted=False),sort_keys=True))
if __name__=="__main__":main()
