"""Independent actual synchronized accelerometer view replication.
Small CAL actor sample deliberately cannot meet WISDM qualification policy.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .benchmark_multichart_acquisition import extract,MHEALTH_SHA,SENSORS
from .benchmark_relation_orientation import endpoint_sha,case
from .prepare_chain_shards import file_hash

SEEDS=(20101,20107,20113,20117,20123,20129)
def prepare(archive,out):
    rows,missing=extract(archive);by=defaultdict(list)
    for u,a,start,x in rows:by[u,a].append(x)
    data={k:np.mean(v,axis=0)for k,v in by.items()if len(v)==4};out.mkdir(parents=True,exist_ok=True);cases=[]
    for i,seed in enumerate(SEEDS):
        rng=np.random.default_rng(seed);g=rng.permutation(np.arange(1,11));a=rng.permutation(np.arange(1,13));F,C,H=tuple(map(int,g[:5])),tuple(map(int,g[5:8])),tuple(map(int,g[8:]));known=tuple(str(v)for v in a[:8]);s=i%3;t=(s+(1 if i<3 else 2))%3;source=SENSORS[s];target=SENSORS[t];stem=f'{seed}-{source}';src={};targets={};counts=[]
        for name,group in [('fit',F),('cal',C),('held',H)]:
            keys=sorted(k for k in data if k[0]in group and (name=='held'or str(k[1])in known));X=np.asarray([data[k][s]for k in keys]);Y=np.asarray([data[k][t]for k in keys]);gg=np.asarray([u for u,a in keys]);aa=np.asarray([str(a)for u,a in keys]);ids=np.asarray([f'{u}:{a}'for u,a in keys]);hashes=np.asarray([endpoint_sha(u,a,source,x)for u,a,x in zip(gg,aa,X,strict=True)])
            src.update({name+'_x':X,name+'_g':gg,name+'_a':aa,name+'_ids':ids,name+'_hash':hashes});p=out/(stem+'-'+name+'-target.npz');np.savez(p,y=Y,ids=ids);targets.update({name+'_target':p.name,name+'_sha':file_hash(p)});counts.append((name,len(X),len(set(gg)),len(set(aa))))
        p=out/(stem+'-src.npz');np.savez(p,**src);cases.append(dict(seed=seed,source=source,target=target,fit=F,cal=C,held=H,known=known,source_file=p.name,source_sha=file_hash(p),counts=counts,**targets))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.mhealth.relation-orientation.v1',archive_sha=MHEALTH_SHA,actual_windows=len(rows),actual_endpoint_aggregates=len(data),missing=missing,cases=cases),sort_keys=True,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.archive:prepare(a.archive,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:cases.append(case(a.shards,c));print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
