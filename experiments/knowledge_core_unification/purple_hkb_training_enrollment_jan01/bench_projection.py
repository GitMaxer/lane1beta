"""Actual source-trained rule/TT exact finite scope projection vs full raw.
No source/held truth used by projection, same frozen numerical function.
"""
from pathlib import Path
import json,time,statistics,zlib,numpy as np
from hashlib import sha256
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.law import train
from .bench_consolidation import make
from .projection import project,scope_grid

def timing(fn,n=20):
    ts=[];v=None
    for _ in range(n):
        t=time.perf_counter();v=fn();ts.append((time.perf_counter()-t)*1e3)
    return v,statistics.median(ts)
def run(seed,rep):
    w=World(seed);o=KnowledgeBody('projection-'+str(seed),sorted({i for s in w.fit+w.cal for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,w.fit,(0,1,2),'fit');w.install(o,w.cal,(0,1,2),'cal');obs=make(o,seed,rep)
    _,_,chosen,_,_=train(obs.tape,seed,features=(8,17));rows=[]
    for f in (8,17):
        law=chosen.get(f);require(law is not None and law.current(),'actual independently source-trained operator')
        spec=law.spec;require(spec.family in ('rule','tt','cp'),'supported true operator family')
        for label,restrict in [('one_axis',{0:(3,)}),('two_fixed',{0:(3,),1:(2,)}),('two_half',{0:(2,3),1:(1,2)}),('three_fixed',{0:(3,),1:(2,),2:(1,)})]:
            support=tuple(restrict.get(i,v)for i,v in enumerate(law.support));grid=scope_grid(spec.shape,support)
            p,m=project(spec,support);q,speed=timing(lambda:p.predict(grid));v,base=timing(lambda:spec.predict(grid));require(q.tobytes()==v.tobytes(),'actual complete finite grid exact')
            # Strong lossless full-operator compression, local only; no
            # opaque artifact publication. Full byte reconstruction verified.
            buf=spec.packed();zipraw=zlib.compress(buf,level=9);require(zlib.decompress(zipraw)==buf,'full exact lossless control')
            rows.append(dict(feature=f,family=spec.family,rank=spec.rank,scope=label,project=m,original_sha=sha256(buf).hexdigest(),full_canonical_bytes=len(buf),lossless_full_bytes=len(zipraw),raw_grid_ms=base,projected_grid_ms=speed))
            # outside scope not accepted even if original numerical spec can predict.
            bad=grid[:1].copy();bad[0,0]=0
            try:p.predict(bad)
            except ValueError:pass
            else:raise ValueError('scope projection allowed outside domain')
            print(seed,rep,f,spec.family,label,m,flush=True)
    return dict(seed=seed,rep=rep,fit=480,cal=128,rows=rows)
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]);rep=sys.argv[2];r=run(seed,rep);Path('projection_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
