"""G96 equal-result serial vs batched actual HKB requalification."""
import json,time,statistics
from .test_current_fpe_alignment import fixture
from .current_fpe_alignment import fit_current_fpe_alignment,project_current_fpe_alignment
from .batch_fpe_alignment import FPEProjectionRequest,batch_project_current_fpe_alignment

def main():
    rows=[]
    for seed in (26701,26703,26707):
        for d in (2,9,24):
            for planes in (32,128):
                b,s,a,bb,p,*_=fixture(seed,d,planes)
                f=fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
                for n in (2,4,6):
                    q=tuple(FPEProjectionRequest(i.left,(k,)*d)for i,k in zip(p[9:9+n],(3,6,9,12,16,0)))
                    ms={'serial':[],'batch':[]}
                    for rep in range(3):
                        for mode in (('serial','batch')if rep%2==0 else('batch','serial')):
                            t=time.perf_counter()
                            if mode=='serial':r=tuple(project_current_fpe_alignment(b,proof=f.proof,request=x.request,depths=x.depths)for x in q)
                            else:v=batch_project_current_fpe_alignment(b,proof=f.proof,requests=q)
                            ms[mode].append((time.perf_counter()-t)*1000)
                        assert r==v.projections
                    rows.append(dict(seed=seed,facets=d,planes=planes,queries=n,serial_calls=sum(x.source_calls for x in r),batch_calls=v.source_calls,serial_bytes=sum(x.source_bytes for x in r),batch_bytes=v.source_bytes,serial_ms=statistics.median(ms['serial']),batch_ms=statistics.median(ms['batch']),exact=n*3))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
