from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .bank import Bank
from ..y395.profile import conservative
from ..y381.receipt import unpack

def actual(path,pin):
 raw=path.read_bytes();assert len(raw)==pin['local_raw_bytes'] and hashlib.sha256(raw).hexdigest()==pin['local_raw_sha256'];c=json.loads(raw)['capture'];a=c['arms']['factor'];groups={}
 for r in a['fit_rows']:
    x=np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int);groups.setdefault(r['source'],[]).append(x)
 b=Bank(a['owner']);
 for s,v in groups.items():b.put(s,0,np.stack(v),owner=a['owner'],generation=b.generation)
 for s in a['probe_subjects']:
    y,r=b.exclude(s,owner=a['owner'],generation=b.generation);np.testing.assert_array_equal(y,a['broad_budgets'][s]);assert r['fit_rows']==30
 return dict(seed=c['manifest']['seed'],sources=len(groups),exact_schedules=len(a['probe_subjects']),exact_coordinates=len(a['probe_subjects'])*16)

def synthetic(n,q):
 rng=np.random.default_rng(20261231+n);g={str(i):rng.integers(0,129,(2,8,2),dtype=np.uint8) for i in range(n)};keys=[str(i) for i in range(min(q,n))];b=Bank('synthetic');start=time.perf_counter()
 for k,v in g.items():b.put(k,0,v,owner='synthetic',generation=b.generation)
 build=time.perf_counter()-start;start=time.perf_counter();a=[conservative(np.concatenate([v for s,v in g.items() if s!=k])) for k in keys];reference=time.perf_counter()-start;start=time.perf_counter();z=[b.exclude(k,owner='synthetic',generation=b.generation)[0] for k in keys];fast=time.perf_counter()-start;np.testing.assert_array_equal(a,z)
 return dict(sources=n,queries=len(keys),build_seconds=build,reference_seconds=reference,cached_seconds=fast,ratio=reference/fast,exact_coordinates=16*len(keys),fixed_histogram_bytes=b._h.nbytes+b._t.nbytes,stored_schedule_bytes=sum(x[1].nbytes for x in b._groups.values()))

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins={x['seed']:x for x in json.loads(a.pins.read_text())};r=[actual(x,pins[int(x.stem)]) for x in a.paths];syn=[synthetic(n,128) for n in (16,256,4096)];a.out.write_text(json.dumps(dict(actual=r,synthetic=syn),sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
