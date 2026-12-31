from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .project import FastBank,project_fast
from ..y418.bank import Bank
from ..y395.profile import conservative
from ..y381.receipt import unpack

def compare(g,keys,owner):
 b=FastBank(owner);t=time.perf_counter()
 for k,v in g.items():b.put(k,0,np.stack(v),owner=owner,generation=b.generation)
 build=time.perf_counter()-t;t=time.perf_counter();a=[conservative(np.concatenate([v for s,v in g.items() if s!=k])) for k in keys];direct=time.perf_counter()-t;t=time.perf_counter();base=[Bank.exclude(b,k,owner=owner,generation=b.generation)[0] for k in keys];greedy=time.perf_counter()-t;t=time.perf_counter();z=[b.exclude(k,owner=owner,generation=b.generation)[0] for k in keys];fast=time.perf_counter()-t;np.testing.assert_array_equal(a,base);np.testing.assert_array_equal(a,z)
 return dict(sources=len(g),queries=len(keys),exact_coordinates=16*len(keys),build_seconds=build,direct_seconds=direct,histogram_greedy_seconds=greedy,fast_seconds=fast,direct_ratio=direct/fast,histogram_ratio=greedy/fast),z

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins={x['seed']:x for x in json.loads(a.pins.read_text())};actual=[];syn=[]
 for x in a.paths:
    raw=x.read_bytes();pin=pins[int(x.stem)];assert len(raw)==pin['local_raw_bytes'] and hashlib.sha256(raw).hexdigest()==pin['local_raw_sha256'];c=json.loads(raw)['capture'];ar=c['arms']['factor'];g={}
    for r in ar['fit_rows']:g.setdefault(r['source'],[]).append(np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int))
    keys=ar['probe_subjects'];report,z=compare(g,keys,ar['owner']);np.testing.assert_array_equal(z,[ar['broad_budgets'][k] for k in keys]);actual.append(dict(seed=c['manifest']['seed'],**report))
 for n in (16,256,4096):
    rng=np.random.default_rng(20261231+n);g={str(i):rng.integers(0,129,(2,8,2),dtype=np.uint8) for i in range(n)};r,_=compare(g,[str(i) for i in range(min(n,128))],'synth');syn.append(r)
 a.out.write_text(json.dumps(dict(actual=actual,synthetic=syn),sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
