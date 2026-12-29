"""Actual native CA3 component with ZANO role-fibre sketch from witnessed core rows.
Untrained controlled CA3 memory, not learned language, no candidate installed.
"""
import argparse,copy,gzip,hashlib,json,time,random,resource
from pathlib import Path
import numpy as np
import torch
from component_probe import observe,digest,score,margin,noisy,unit
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from knowledge_core import KnowledgeCore,Evidence,Cue
SEEDS=(15401,15413,15419)

def source_row(k,scope,occ,roles,raw):
    for j in range(2):
        e=Evidence(scope,f"{occ}:{j}",occ,f"w{j}",f"{occ}:group{j}",-1,"append",tuple(zip(k.roles,roles)))
        k.observe(e);raw.append(e.__dict__)
def run(seed):
    rng=np.random.default_rng(seed);gstate=torch.get_rng_state().clone()
    nstate=np.random.get_state();pystate=random.getstate()
    k=KnowledgeCore(roles=("source","target"));base=Hippocampus(HippocampusCfg(),seed=seed)
    before=digest(base);rng_before=base._rng.get_state().clone();raw=[];records=[]
    for i in range(8):
        scope=f"scene{i}";a,b,u,v=(f"e{i}:{j}"for j in range(4))
        for x in (a,b,u,v):k.add_anchor(x,rng.normal(size=64))
        source_row(k,scope,"ab",(a,b),raw);source_row(k,scope,"ba",(b,a),raw)
        # actual ZANO graph indexes only qualified full-role source receipts.
        _,fib,_,auth,facets=k._scope(scope)
        assert set(auth)=={"ab","ba"}
        # Both routes share exact stable entity anchors and 64D input energy.
        bag=k.anchors.code(a)+k.anchors.code(b)
        for mode in ("bag","zano_fiber"):
            xs=[unit(torch.from_numpy(np.array(bag,dtype=np.float32))) for _ in range(2)] if mode=="bag" else [unit(torch.from_numpy(np.asarray(fib.sketch(o),dtype=np.float32).copy()))for o in ("ab","ba")]
            uk=unit(torch.from_numpy(np.asarray(k.anchors.code(u)+k.anchors.code(v),dtype=np.float32).copy()))if mode=="bag"else unit(torch.from_numpy(np.asarray(fib.bind("source",u)+fib.bind("target",v),dtype=np.float32).copy()))
            h=copy.deepcopy(base);anchor_obs=[observe(base,x)for x in xs]
            for obs in anchor_obs:h.reset_ca3_sequence();h.ca3_store(obs["pre"])
            h.reset_ca3_sequence();bank=[h._binarize(o["pre"])>0 for o in anchor_obs];old=digest(h);oldrng=h._rng.get_state().clone()
            trials=[]
            for owner,x in enumerate(xs):
                for noise in (0.,.25,.5):
                    ng=torch.Generator().manual_seed(seed*10000+i*100+owner*10+int(noise*4))
                    q=noisy(x,ng,noise);a0=observe(h,q);sham=observe(h,q,True)
                    p0=score(a0["pre"],bank);p1=score(a0["post"],bank);ps=score(sham["post"],bank)
                    trials.append(dict(owner=owner,noise=noise,input=q.tolist(),energy=float(q.square().sum()),pre=a0["pre"].tolist(),post=a0["post"].tolist(),sham=sham["post"].tolist(),
                              dg=a0["dg"].tolist(),pre_margin=margin(p0,owner),post_margin=margin(p1,owner),sham_margin=margin(ps,owner),frob=a0["recurrent_rms"],sham_frob=sham["recurrent_rms"],steps=a0["steps"],sham_steps=sham["steps"]))
            z=observe(h,uk);ss=score(z["post"],bank)
            # Actual independent source authority is missing. Despite native
            # read, the live core never issues an observed endpoint.
            q=Cue("source",u,())
            denial=k.query(scope,(q,),"target")
            assert denial.status=="candidate_only" and denial.identity is None and not denial.direction
            assert digest(h)==old and torch.equal(h._rng.get_state(),oldrng)and h.tick_n==base.tick_n
            records.append(dict(seed=seed,pair=i,mode=mode,source_equal=torch.equal(xs[0],xs[1]),ec_equal=torch.equal(anchor_obs[0]["ec"],anchor_obs[1]["ec"]),dg_equal=torch.equal(anchor_obs[0]["dg"],anchor_obs[1]["dg"]),pre_equal=torch.equal(bank[0],bank[1]),gram_equal=facets["ab"]==facets["ba"],bank=[b.tolist()for b in bank],trials=trials,unknown=dict(scores=ss,margin=abs(ss[0]-ss[1]),authority=denial.status),owner_unchanged=True))
    assert digest(base)==before and torch.equal(base._rng.get_state(),rng_before)and torch.equal(torch.get_rng_state(),gstate)and random.getstate()==pystate
    nn=np.random.get_state();assert nn[0]==nstate[0] and np.array_equal(nn[1],nstate[1])and nn[2:]==nstate[2:]
    return dict(seed=seed,records=records,observations=raw,anchors={i:v.tolist()for i,v in k.anchors.mapping().items()},base_unchanged=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);t=time.monotonic();runs=[run(s)for s in SEEDS]
    summary={}
    for mode in ("bag","zano_fiber"):
        rows=[p for r in runs for p in r["records"]if p["mode"]==mode];ts=[v for p in rows for v in p["trials"]]
        summary[mode]=dict(pair_count=len(rows),source_alias=sum(p["source_equal"]for p in rows),ec_alias=sum(p["ec_equal"]for p in rows),dg_alias=sum(p["dg_equal"]for p in rows),pre_alias=sum(p["pre_equal"]for p in rows),gram_alias=sum(p["gram_equal"]for p in rows),unknown_nonzero_margin=sum(p["unknown"]["margin"]>0 for p in rows),unknown_authorized=0,by_noise={str(n):{k:sum(v[k+"_margin"]>0 for v in ts if v["noise"]==n)for k in ("pre","post","sham")}for n in (0.,.25,.5)},max_input_energy_delta=max(abs(v["energy"]-1)for v in ts),max_frob_delta=max(abs(v["frob"]-v["sham_frob"])for v in ts))
    out=a.out.with_suffix(".raw.json.gz")
    with out.open("wb")as f,gzip.GzipFile(filename="",fileobj=f,mtime=0,compresslevel=5)as z:z.write(json.dumps(runs,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    result=dict(status="component_only",seeds=SEEDS,summary=summary,raw_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),native_source_sha256=hashlib.sha256(Path(__import__("ziwago.memory.hippocampus",fromlist=[""]).__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
