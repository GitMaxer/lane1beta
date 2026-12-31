"""M231 isolated repeated compact chart reads, real ExperienceCore contracts
on synthetic HKB fixtures. Compare against full requalification per query,
not a native runtime acceleration. No owner changes during measurements.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import world,HOME
from .reliable_chart_delta import principal_delta
from .experience_chart_archive import qualified_pack,qualified_unpack
from .prepared_experience_chart import PreparedExperienceChart
def panel(n,seed):
    rng=np.random.default_rng(seed);w=world(seed,n);core=ExperienceCore(w.body,'prepared-chart',scope=HOME[0]);receipts=tuple(w.receipts['held-0'])
    u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));d=principal_delta(u,v).select([0,2,4,6])
    generation=core.digest();qual=dict(expected_generation=generation,scope=HOME[0],context=HOME[1],model_pin=sha256(b'prepared fixture').hexdigest())
    raw=qualified_pack(core,d,receipts,**qual);x=rng.normal(size=(32,47));a=[];b=[];count=0;prep=[]
    for _ in range(3):
        start=time.perf_counter();q=PreparedExperienceChart(core,raw,u,receipts,**qual);prep.append(time.perf_counter()-start)
        t=time.perf_counter();first=[qualified_unpack(core,raw,u,receipts,**qual).project(row,u) for row in x];a.append(time.perf_counter()-t)
        t=time.perf_counter();second=[q.project(core,row,expected_generation=generation) for row in x];b.append(time.perf_counter()-t)
        for f,s in zip(first,second):assert np.array_equal(f,s);count+=1
        q.close();assert core.digest()==generation
    return dict(n=n,source_receipts=2*n,owner_bytes=len(core.snapshot()),record_bytes=len(raw),queries=32,repeats=3,exact=count,cold_s=float(np.median(a)),prepared_s=float(np.median(b)),prepare_s=float(np.median(prep)),speedup=float(np.median(a)/np.median(b)),end_to_end_speedup=float(np.median(a)/(np.median(b)+np.median(prep))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    panels=[]
    for n in (4,16,64):
        r=panel(n,9547+n);panels.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='detached quiescent CPU read cache of existing source owner snapshot, synthetic HKB fixture, no native or concurrent guarantee',panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
