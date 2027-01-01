"""A43 continuous trajectory of dependency graph, surface vs canonical tour."""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from .benchmark_parallel_topology import PINS,graphs,codes,fpe,cca,transform,rank
from .benchmark_blue_hmt_roles import unit
from .topology_tour import canonical_tour

def tours(path,expected):
    if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError("source pin")
    data={}
    for block in path.read_text().split("\n\n"):
        label=None;heads={}
        for line in block.splitlines():
            if line.startswith("# sent_id = "):label=line[12:]
            r=line.split("\t")
            if len(r)==10 and r[0].isdigit()and r[6].isdigit():heads[int(r[0])]=int(r[6])
        if heads:
            o,s=canonical_tour(heads)
            data[label]=(heads,o,s)
    return data

def frames(data,tour,ids,seed):
    rng=np.random.default_rng(seed);W=rng.normal(size=(12,3))*3;A=rng.normal(size=(12,2))*3;G=rng.normal(size=(8,4))*3
    out={m:[]for m in ("surface","canonical")}
    for label in ids:
        d,e,g=data[label];h,order,sizes=tour[label];N=len(h)
        # depth computed from exact source tree; use topology-only degree
        # and subtree shape on each ordered trajectory.
        degree={i:0 for i in h}
        for j in h.values():
            if j:degree[j]+=1
        depth={}
        for i in h:
            n=0;j=i
            while h[j]:n+=1;j=h[j]
            depth[i]=n
        for mode,seq in (("surface",sorted(h)),("canonical",order)):
            z=np.asarray([(np.log1p(depth[i])/np.log(16),np.log1p(sizes[i])/np.log(128),j/max(N-1,1))for j,i in enumerate(seq)])
            out[mode].append(np.concatenate((unit(fpe(d,A)),unit(fpe(z,W)),unit(fpe(g[None],G))))/np.sqrt(3))
    return {k:np.asarray(v)for k,v in out.items()}

def run(seed,assets):
    paths={k:assets/("ud-pud"if k=="en"else "ud-parallel")/f"{k}_pud-ud-test.conllu"for k in PINS}
    data={k:graphs(p,PINS[k])for k,p in paths.items()};tour={k:tours(p,PINS[k])for k,p in paths.items()}
    ids=sorted(set.intersection(*(set(d)for d in data.values())))
    rng=np.random.default_rng(seed);ix=rng.permutation(len(ids));fit,cal,held=ix[:600],ix[600:800],ix[800:]
    allcodes={k:frames(d,tour[k],ids,seed)for k,d in data.items()};base={k:codes(d,ids,seed)[0]for k,d in data.items()};out={}
    for lang in ("de","fr","ja"):
        result={}
        for mode,x,y in [("orderless",base["en"],base[lang])]+[(m,allcodes["en"][m],allcodes[lang][m])for m in ("surface","canonical")]:
            result[mode]=rank(unit(x[held])@unit(y[held]).T)
            opts=[]
            for ridge in (.05,.2,1.):
                M=cca(x[fit],y[fit],ridge,(24,24,16));a,b=transform(x[cal],y[cal],M);opts.append((rank(a@b.T)["mrr"],ridge,M))
            _,r,m=max(opts,key=lambda x:x[0]);a,b=transform(x[held],y[held],m);result[mode+"_aligned"]=dict(ridge=r,**rank(a@b.T))
        out[lang]=result
    return dict(seed=seed,aligned=len(ids),held=len(held),results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    rows=[]
    for s in (10501,10502,10503): # paired with A42 same split
        q=run(s,a.assets);rows.append(q);print(s,{k:{n:round(v["top1"],3)for n,v in z.items()}for k,z in q["results"].items()},flush=True)
        Path(__file__).with_name("A43_RESULTS.json").write_text(json.dumps(dict(scope="parallel PUD graph trajectory topology only, paired A42 split",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
