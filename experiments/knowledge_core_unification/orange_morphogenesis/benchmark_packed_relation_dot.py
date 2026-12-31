"""M341 real observed OEWN weighted scoring by popcount vs exact dense decode."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationMicrozone
from .packed_relation_dot import packed_integer_dot
from .corpus_context_bank import _digest_array
def run(seed,ids,sources,width):
    rng=np.random.default_rng(seed+341000);a=RelationAtlas(ids,REL,seed,width,packed=True);choices=sorted(sources,key=lambda s:s.subject);spec=[]
    for lo,hi in [(1,3),(4,10),(11,50),(51,200)]:
        group=[s for s in choices if lo<=len(s.edges)<=hi];spec.extend(group[i] for i in rng.permutation(len(group))[:3])
    cases=[]
    for s in spec:
        role=s.edges[0][0];z=RelationMicrozone(a,s,layout='joint');q=z._memory*a._roles[role];row=[]
        for start,stop in [(0,256),(256,512),(512,1024),(0,width)]:
            times={m:[] for m in ('dense','popcount')};dig=None
            for rep in range(3):
                for mode in ('dense','popcount') if rep%2==0 else ('popcount','dense'):
                    t=time.perf_counter()
                    if mode=='dense':
                        out=np.empty(len(ids),np.float32)
                        for i in range(0,len(ids),8192):out[i:i+8192]=a.key_rows(slice(i,i+8192),start,stop).astype(np.float32)@q[start:stop].astype(np.float32)
                    else:out=packed_integer_dot(a,q[start:stop],start,stop).astype(np.float32)
                    times[mode].append(time.perf_counter()-t);d=_digest_array(out)
                    if dig is None:dig=d
                    assert d==dig
            row.append(dict(start=start,stop=stop,exact=True,digest=dig,median_decode_seconds=float(np.median(times['dense'])),median_popcount_seconds=float(np.median(times['popcount']))))
        cases.append(dict(degree=len(s.edges),role=role,rows=row))
    return dict(seed=seed,width=width,has_native_popcount=hasattr(np,'bitwise_count'),cases=cases)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed,width in [(341101,1024),(341111,1024),(341121,4096)]:
        x=run(seed,ids,s,width);panels.append(x);print(seed,width,[(c['degree'],round(sum(r['median_decode_seconds'] for r in c['rows'])/sum(r['median_popcount_seconds'] for r in c['rows']),3)) for c in x['cases']],flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source-weighted integer dot popcount, full atlas exact scores, detached',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
