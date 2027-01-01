import json,time,sys,hashlib
from pathlib import Path
import numpy as np
from incremental_scalar_bundle import ScalarBundle
from immutable_scalar_bundle import ImmutableScalarBundle
def run(doc):
    out=[]
    for r in doc['rows']:
        roles=tuple(r['roles']);x=np.array(r['samples']);seed=r['seed'];lo=np.zeros(len(roles));hi=np.full(len(roles),2.);lo[-2]=.1;hi[-1]=1.
        for d in(512,4096):
            for q in(64,256):
                levels=[tuple(map(int,row))for row in np.rint((x-lo)/(hi-lo)*q)]
                for mode in(False,True):
                    a=ScalarBundle(roles,d,q,seed,levels[0],mode);b=ImmutableScalarBundle(roles,d,q,seed,levels[0],mode);times=[0.,0.];full=0.
                    assert a.config==b.config
                    for i,l in enumerate(levels[1:],1):
                        z=[None,None]
                        for j in((0,1)if i%2==0 else(1,0)):
                            o=(a,b)[j];t=time.perf_counter();z[j]=o.advance(i,l,o.pin);times[j]+=time.perf_counter()-t
                        assert z[0]==z[1]and a.pin==b.pin and np.array_equal(a.trace,b.trace)
                        t=time.perf_counter();ref=a.recompute(l);full+=time.perf_counter()-t;assert np.array_equal(ref,b.trace)
                    out.append(dict(seed=seed,d=d,q=q,stateless=mode,exact_transitions=len(levels)-1,strict_s=times[0],immutable_s=times[1],full_s=full,persistent_bytes=b.persistent_bytes))
    return out
if __name__=='__main__':
    raw=Path(sys.argv[1]).read_bytes();doc=json.loads(raw);assert doc['status']=='complete'
    Path(sys.argv[2]).write_text(json.dumps(dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),rows=run(doc)),indent=2)+'\n')
