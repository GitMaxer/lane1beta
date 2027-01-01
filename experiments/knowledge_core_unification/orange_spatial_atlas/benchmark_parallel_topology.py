"""A42 cross-lingual continuous topology geometry on aligned UD PUD.

Use only source graph topology and relative positions, never words or
POS/deprel names. Source-declared parallel sent_id provides FIT/CAL/HELD
pair supervision; held sentence retrieval is not translation.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from .benchmark_blue_hmt_roles import unit

PINS={"en":"c80584f2bc2b31d5bada78a1136f9feec7ac49e5e18898db02dea434b5b8f0aa",
"de":"a530bdb50349bbd7c13706b6a759a9d73e8f514fff41fbf27149e914b0c3e723",
"fr":"4dfed37b83d76e77fd2e9963d0be00d723e9a010e7e2a746f8b7640c48063c10",
"ja":"7ac51383189bdf5513102f9f8ac7ee1b967d5449f8c2dc1a9108fa21a8f1a688"}

def graphs(path,expected):
    if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError("pinned PUD")
    out={}
    for block in path.read_text().split("\n\n"):
        sent_id=None;heads={}
        for line in block.splitlines():
            if line.startswith("# sent_id = "):sent_id=line[12:]
            r=line.split("\t")
            if len(r)==10 and r[0].isdigit()and r[6].isdigit():heads[int(r[0])]=int(r[6])
        if not heads:continue
        if not sent_id or sent_id in out:raise ValueError("exact parallel identity")
        n=len(heads);degree={i:0 for i in heads};roots=[]
        for i,j in heads.items():
            if j==0:roots.append(i)
            elif j in degree:degree[j]+=1
            else:raise ValueError("invalid graph edge")
        if len(roots)!=1:raise ValueError("one root")
        depth={}
        for i in heads:
            seen=set();j=i
            while j:
                if j in seen:raise ValueError("cycle")
                seen.add(j);j=heads[j]
            depth[i]=len(seen)-1
        local=np.asarray([(np.log1p(depth[i])/np.log(16),np.log1p(degree[i])/np.log(16))for i in heads])
        edge=np.asarray([((heads[i]-i)/n,np.log1p(depth[i])/np.log(16))for i in heads if heads[i]])
        if not len(edge):edge=np.zeros((1,2))
        info=np.array([np.log1p(n)/np.log(128),roots[0]/n,np.log1p(max(depth.values()))/np.log(16),np.mean(np.asarray(list(degree.values()))>1)])
        out[sent_id]=(local,edge,info)
    return out

def fpe(a,W):
    z=a@W.T;return np.stack((np.cos(z),np.sin(z)),axis=-1).reshape(len(a),-1).mean(0)

def codes(data,ids,seed):
    rng=np.random.default_rng(seed);W=[rng.normal(size=(12,2))*3,rng.normal(size=(12,2))*3,rng.normal(size=(8,4))*3]
    c=[];r=[];length=[]
    for i in ids:
        a,b,g=data[i];c.append(np.concatenate([unit(fpe(a,W[0])),unit(fpe(b,W[1])),unit(fpe(g[None,:],W[2]))])/np.sqrt(3))
        # Fixed topology histogram baseline (24+24+16), comparable
        # input observations, same stored point width.
        u=np.histogram2d(a[:,0],a[:,1],bins=(6,4),range=((0,1.5),(0,1.5)))[0].ravel()
        v=np.histogram2d(b[:,0],b[:,1],bins=(6,4),range=((-1,1),(0,1.5)))[0].ravel()
        z=np.concatenate((g,g*g,np.sin(np.pi*g),np.cos(np.pi*g)))
        r.append(np.concatenate((unit(u),unit(v),unit(z)))/np.sqrt(3));length.append(g[0])
    return np.asarray(c),np.asarray(r),np.asarray(length)

def cca(x,y,ridge,parts):
    out=[];start=0
    for d in parts:
        a,b=x[:,start:start+d],y[:,start:start+d];start+=d
        ma,mb=a.mean(0),b.mean(0);a=a-ma;b=b-mb
        def white(z):
            C=z.T@z/len(z);l,u=np.linalg.eigh(C+max(np.trace(C)/len(C)*ridge,1e-8)*np.eye(len(C)))
            return (u*(1/np.sqrt(l)))@u.T
        wa,wb=white(a),white(b);u,s,v=np.linalg.svd(wa@a.T@b@wb/len(a),full_matrices=False)
        # Keep all coordinates, weight stable aligned directions.
        gain=np.sqrt(np.clip(s,0,1)+.01)
        out.append((ma,mb,wa@u*gain,wb@v.T*gain))
    return out

def transform(x,y,model):
    a=[];b=[];start=0
    for ma,mb,wa,wb in model:
        d=len(ma);a.append(unit((x[:,start:start+d]-ma)@wa));b.append(unit((y[:,start:start+d]-mb)@wb));start+=d
    return np.concatenate(a,1)/np.sqrt(len(model)),np.concatenate(b,1)/np.sqrt(len(model))

def rank(S):
    y=np.arange(len(S));order=np.argsort(-S,axis=1,kind="stable");r=np.argmax(order==y[:,None],axis=1)+1
    return dict(n=len(S),top1=float(np.mean(r==1)),top10=float(np.mean(r<=10)),mrr=float(np.mean(1/r)))

def run(seed,assets):
    datasets={k:graphs(assets/("ud-pud"if k=="en"else "ud-parallel")/f"{k}_pud-ud-test.conllu",v)for k,v in PINS.items()}
    ids=sorted(set.intersection(*(set(d)for d in datasets.values())))
    rng=np.random.default_rng(seed);ix=rng.permutation(len(ids));fit,cal,held=ix[:600],ix[600:800],ix[800:]
    allcodes={k:codes(d,ids,seed)for k,d in datasets.items()};out={}
    for lang in ("de","fr","ja"):
        en=allcodes["en"];other=allcodes[lang];res={"length":rank(-abs(en[2][held,None]-other[2][None,held]))}
        for name,x,y in (("fpe",en[0],other[0]),("histogram",en[1],other[1])):
            res[name]=rank(unit(x[held])@unit(y[held]).T)
            for mode,parts in (("local",(24,24,16)),("dense",(64,))):
                opts=[]
                for ridge in (.05,.2,1.):
                    m=cca(x[fit],y[fit],ridge,parts);a,b=transform(x[cal],y[cal],m);s=rank(a@b.T)["mrr"];opts.append((s,ridge,m))
                _,r,m=max(opts,key=lambda z:z[0]);a,b=transform(x[held],y[held],m);res[name+"_"+mode]=dict(ridge=r,**rank(a@b.T))
        out[lang]=res
    return dict(seed=seed,aligned=len(ids),fit=len(fit),cal=len(cal),held=len(held),results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    rows=[]
    for s in (10501,10502,10503):
        q=run(s,a.assets);rows.append(q);print(s,{k:{n:round(v["top1"],3)for n,v in z.items()}for k,z in q["results"].items()},flush=True)
        Path(__file__).with_name("A42_RESULTS.json").write_text(json.dumps(dict(scope="parallel PUD graph topology only, source sentence IDs aligned; no words/labels, no translation",pins=PINS,rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
