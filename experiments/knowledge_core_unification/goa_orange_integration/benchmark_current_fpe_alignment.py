"""Actual HKB controlled paired geometry, no learned semantic claim."""
import json,time
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_current_fpe_alignment import fixture
from .current_fpe_alignment import fit_current_fpe_alignment,project_current_fpe_alignment

def main():
    rows=[]
    for seed in (26701,26703,26707):
        for d in (2,9,24):
            for planes in (32,128):
                b,s,a,bb,p,points,perm=fixture(seed,d,planes)
                t=time.perf_counter()
                f=fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
                elapsed=(time.perf_counter()-t)*1000
                row=dict(seed=seed,facets=d,planes=planes,status=f.status,fit_ms=elapsed,fit_reads=f.source_calls)
                if f.proof is None: rows.append(row);continue
                row.update(cal_error=f.proof.max_cal_error,permutation_exact=f.proof.model.permutation==perm,depths=[])
                for depth in (3,6,12):
                    radii=[];errors=[];identity=[];calls=[];ms=[];violations=0
                    for i in range(9,15):
                        ts=time.perf_counter();x=project_current_fpe_alignment(b,proof=f.proof,request=p[i].left,depths=(depth,)*d)
                        ms.append((time.perf_counter()-ts)*1000);calls.append(x.source_calls)
                        target=np.remainder(bb.matrix@(points[i]@_SIMPLEX).ravel()+bb.bias,1.)
                        a0=np.remainder(a.matrix@(points[i]@_SIMPLEX).ravel()+a.bias,1.)
                        dist=np.abs(np.remainder(np.asarray(x.centers)-target+.5,1.)-.5)
                        radius=np.asarray(x.radii);violations+=int((dist>radius+1e-9).sum())
                        errors.extend(dist);radii.extend(radius);identity.extend(np.abs(np.remainder(a0-target+.5,1.)-.5))
                    row['depths'].append(dict(depth=depth,violations=violations,coordinates=len(errors),mean_radius=float(np.mean(radii)),mean_center_error=float(np.mean(errors)),identity_control_error=float(np.mean(identity)),reads=sum(calls),median_ms=float(np.median(ms))))
                rows.append(row)
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
