"""M314 high-degree actual OEWN role sharding vs expanding dimensions.
Same nested 4096D atlas for all arms, full 107k competitor scan each shard.
Source counts and hash routing at write; no target fills. Role targets
preselected by degree only. Compare one role field 1024/4096 and 2/4/8
shards each max1024; measure logical successful widths and actual CPU time.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationMicrozone
from .prepared_relation_prefix import admit_prefix
from .sharded_relation_role import ShardedRelationRole

def run(seed,ids,sources):
    atlas=RelationAtlas(ids,REL,seed,4096);rng=np.random.default_rng(seed+314000);strata={(8,15):[],(16,30):[],(31,100000):[]}
    for s in sources:
        for r,n in Counter(r for r,t in s.edges).items():
            for k,v in strata.items():
                if k[0]<=n<=k[1]:v.append((s,r,n));break
    spec=[]
    for k,v in strata.items():spec.extend(v[i] for i in rng.permutation(len(v))[:min(8,len(v))])
    arms={};widths=(256,512,1024)
    for mode in ('split1024','split4096','shard2','shard4','shard8'):
        rows=[];t0=time.perf_counter()
        for s,role,n in spec:
            targets={t for r,t in s.edges if r==role};assert len(targets)==n
            if mode.startswith('split'):
                z=RelationMicrozone(atlas,s,layout='split');ws=widths if mode=='split1024' else widths+(2048,4096);r=admit_prefix(z,role,ws,expected_pin=z.pin());got=set(r.candidate.targets) if r is not None else set();logical=r.candidate.width if r is not None else 0;maxw=logical;shards=int(r is not None)
            else:
                z=ShardedRelationRole(atlas,s,role,buckets=int(mode[-1]));r=z.read(widths,expected_pin=z.pin());got=set(r.targets) if r is not None else set();logical=r.total_width if r is not None else 0;maxw=r.max_width if r is not None else 0;shards=len(r.parts) if r is not None else 0
            assert not got or got==targets;rows.append(dict(degree=n,role=role,qualified=r is not None,targets=n,recovered=len(got),logical_width=logical,max_width=maxw,occupied_shards=shards))
        arms[mode]=dict(seconds=time.perf_counter()-t0,rows=rows)
    # Genuine source correction on a successful high-degree role. Preserve
    # all unrelated shard receipts exactly when only one target is revoked.
    s,role,n=max(spec,key=lambda x:x[2]);z=ShardedRelationRole(atlas,s,role,buckets=8);x=z.read(widths,expected_pin=z.pin());life=None
    if x is not None:
        target=x.targets[0];b=z.bucket(target);old=z.pin();new=z.revoke(target,expected_pin=old,expected_source=s.digest());assert z.read(widths,expected_pin=old) is None;y=z.read(widths,expected_pin=new)
        if y is not None:assert set(y.targets)==set(x.targets)-{target} and tuple(v for v in x.parts if v[0]!=b)==tuple(v for v in y.parts if v[0]!=b)
        life=dict(degree=n,stale_refused=True,updated_qualified=y is not None,unaffected_shards=len([v for v in x.parts if v[0]!=b]) if y is not None else 0)
    return dict(seed=seed,queries=len(spec),arms=arms,withdrawal=life)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (314101,314111,314121):
        x=run(seed,ids,s);panels.append(x);print(seed,{m:(sum(r['qualified'] for r in v['rows']),sum(r['recovered'] for r in v['rows']),v['seconds']) for m,v in x['arms'].items()},x['withdrawal'],flush=True)
    a.out.write_text(json.dumps(dict(scope='high-degree actual OEWN role sharding, same nested atlas and full competition, logical successful width vs CPU time, exact source lifecycle',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
