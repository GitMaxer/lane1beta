"""A82 actual observed typed source lifecycle, current owner lease and
local unchanged-support requalification. Visibility mutation is benchmark
only, no claim WordNet changed. No readout selection or native permission.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_hierarchical_atlas import PIN
from .benchmark_nested_typed_lifecycle import W,refuse
from .nested_typed_owner import NestedTypedOwner

def run(seed,ids,edges):
    g=groups(edges);rng=np.random.default_rng(seed);eligible=sorted(h for h,z in g.items()if 3<=len(z)<=24)
    sample=rng.choice(eligible,128,replace=False);owner=NestedTypedOwner();counts=dict(charts=0,base_prefix=0,extended_role_refresh=0,protected_refresh=0,
        changed_role_refused=0,stale_lease_refused=0,forged_refused=0,retired_refused=0,exact_restore=0,protected_coords=0,current_wire=0)
    cost=[]
    for h in sample:
        allr=g[int(h)];roles=sorted(allr);newrole,edit,protect=map(int,rng.choice(roles,3,replace=False))
        initial={r:set(v)for r,v in allr.items()if r!=newrole};identity=ids[int(h)] if isinstance(ids,list)else str(h)
        a=W(identity,0,initial);b=W(identity,1,allr);t0=time.perf_counter()
        l=owner.register(a,seed);base=owner.read(l);old=owner.issue_role(l,edit);other=owner.issue_role(l,protect)
        m=owner.extend(l,b);x=owner.read(m);assert base.payload==x.prefix(64);counts['base_prefix']+=1
        counts['stale_lease_refused']+=refuse(lambda:owner.read(l))
        other256=owner.refresh_role(m,other,width=256);old256=owner.refresh_role(m,old,width=256);counts['extended_role_refresh']+=2
        n=owner.extend(m);z=owner.read(n);assert x.payload==z.prefix(256);counts['base_prefix']+=1
        other512=owner.refresh_role(n,other256,width=512);old512=owner.refresh_role(n,old256,width=512);counts['extended_role_refresh']+=2
        counts['stale_lease_refused']+=refuse(lambda:owner.verify_packet(m,x.wire()))
        # Complete actual observed role removal (benchmark staged
        # visibility) retains other bands exactly at same chart.
        revision={r:set(v)for r,v in allr.items()if r!=edit};c=W(identity,2,revision)
        p=owner.revise(n,c,edit);q=owner.read(p)
        assert owner.refresh_role(p,other512).local_pin==other512.local_pin;counts['protected_refresh']+=1
        counts['changed_role_refused']+=refuse(lambda:owner.refresh_role(p,old512))
        counts['changed_role_refused']+=refuse(lambda:owner.issue_role(p,edit))
        counts['stale_lease_refused']+=refuse(lambda:owner.read(n))
        for r,spans in z.layout:
            if r==edit:continue
            assert z.role_geometry(r)==q.role_geometry(r);counts['protected_coords']+=sum(2*(j-i)for i,j in spans)
        last=W(identity,3,allr);end=owner.revise(p,last,edit);restored=owner.read(end);assert restored.payload==z.payload;counts['exact_restore']+=1
        counts['changed_role_refused']+=refuse(lambda:owner.refresh_role(end,old512))
        assert owner.refresh_role(end,other512).local_pin==other512.local_pin;counts['protected_refresh']+=1
        fresh=owner.issue_role(end,edit);assert fresh.version==old512.version+2
        counts['forged_refused']+=refuse(lambda:owner.refresh_role(end,replace(other512,version=other512.version+1)))
        counts['forged_refused']+=refuse(lambda:owner.refresh_role(end,replace(other512,role=edit)))
        assert owner.verify_packet(end,restored.wire())==restored;counts['current_wire']+=1
        owner.retire(end);counts['retired_refused']+=refuse(lambda:owner.read(end));counts['retired_refused']+=refuse(lambda:owner.register(a,seed))
        counts['charts']+=1;cost.append(time.perf_counter()-t0)
    return dict(seed=seed,eligible=len(eligible),count=counts,median_sequence_ms=1000*float(np.median(cost)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13401,13402,13403):
        out.append(run(seed,ids,edges));print(out[-1],flush=True)
        Path(__file__).with_name('A82_RESULTS.json').write_text(json.dumps(dict(scope='Fresh actual OEWN observed roles, staged visibility updates, current local lease and unchanged-role requalification, no stale/foreign or resurrection, no authority or native execution',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
