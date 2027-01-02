"""Controlled actual current HKB comparison, same source/CAL/HELD packets."""
import json
from time import perf_counter
from dataclasses import replace
import numpy as np
from .cross_space import extract
from .phase_alignment_hkb import fit_phase_current,project_phase_current
from .phase_alignment import fit_orientation,real_planes,complex_planes
from .test_phase_alignment_hkb import fixture
from .test_cross_space import witness

def benchmark(seed):
    b,s,f,c,h,coords,z,y=fixture(seed);prior=b.dumps();t=perf_counter();a=fit_phase_current(b,s,f,c,permute=True,tolerance=1e-10);fit_ms=1000*(perf_counter()-t);proof=a.proof
    assert a.status=='candidate_available';out=[]
    for i,v in enumerate(h):
        t=perf_counter();p=project_phase_current(b,proof,v.anchor,v.packets[0]);phase_ms=1000*(perf_counter()-t);assert p.status=='numeric_candidate_only'
        # Strong full real affine map; same explicit exact support and query reads.
        t=perf_counter();atlas=extract(b,tuple(r.spec for r in proof.support)+(replace(s[0],key='query',packets=(v.packets[0],)),));regions=tuple(atlas.region(sj.key)for sj in s);X,Y=(np.asarray([r.point(q.anchor).coordinate for q in f])for r in regions)
        W=np.linalg.lstsq(np.column_stack((X,np.ones(len(X)))),Y,rcond=None)[0];C=np.asarray([regions[0].point(q.anchor).coordinate for q in c]);T=np.asarray([regions[1].point(q.anchor).coordinate for q in c]);assert np.max(abs(np.column_stack((C,np.ones(len(C))))@W-T))<1e-10
        x=np.asarray(atlas.region('query').point(v.anchor).coordinate);d=np.r_[x,1.]@W;phase=d[::2]+1j*d[1::2];phase/=abs(phase);full_ms=1000*(perf_counter()-t);truth=y[14+i]/abs(y[14+i])
        out.append(dict(seed=seed,held=i,phase_error=float(np.max(abs(np.asarray(p.candidate)-truth))),full_error=float(np.max(abs(phase-truth))),phase_calls=p.hkb_calls,full_calls=atlas.hkb_calls,phase_bytes=p.receipt_bytes,full_bytes=atlas.receipt_bytes,phase_ms=phase_ms,full_ms=full_ms,phase_model_bytes=proof.model.parameter_bytes,phase_diagnostic_bytes=8*len(proof.model.resultant),full_model_bytes=W.nbytes,phase_fit_ms=fit_ms))
    assert b.dumps()==prior
    # Fresh FIT receipt same numeric observation, old authority stale.
    b.write(witness('left','left:0','ent0',coords[0][0],'actor0:0',labels=s[0].labels,source='left:0:0',revision=1),expected_prior=0)
    assert project_phase_current(b,proof,h[0].anchor,h[0].packets[0]).status=='stale_support'
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.phase-alignment-hkb.v1',rows=[r for s in range(12)for r in benchmark(s)]),sort_keys=True,allow_nan=False))
