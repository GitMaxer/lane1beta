"""Controlled typed exact affine chart synchronization on disjoint FIT pairs."""
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
from .test_cycle_sync_hkb import fixture
from .cycle_sync_hkb import fit_sync_hkb,project_sync_current
from .cross_space import extract


def run():
    out=[]
    for seed in (41,43):
        for width in (4,8):
            b,s,p,c,q,setup,coords=fixture(seed,width);before=b.dumps();a=fit_sync_hkb(b,s,p,c,tolerance=.025);rows=[]
            for proof in a.proofs:
                for target in (1,2):
                    for v in q[:2]:
                        row=project_sync_current(b,proof,0,target,v);assert row.status=='numeric_candidate_only';rows.append((proof,target,v,row))
            commit=sha256(json.dumps([(p.model.kind,t,v.anchor,r.numerical_target_candidate)for p,t,v,r in rows],separators=(',',':')).encode()).hexdigest()
            audit=extract(b,tuple(replace(s[i],packets=s[i].packets[-len(q):])for i in (1,2)))
            for proof,target,v,row in rows:
                truth=np.asarray(audit.region(s[target].key).point(v.anchor).coordinate);err=float(np.max(np.abs(truth-row.numerical_target_candidate)))
                out.append(dict(seed=seed,width=width,model=proof.model.kind,target=target,route_count=len(proof.routes),max_abs_error=err,fit_rows=a.fit_rows,fit_groups=a.fit_groups,cal_groups=a.cal_groups,
                    setup_reads=setup.hkb_calls,setup_bytes=setup.receipt_bytes,hkb_fit_calls=a.hkb_calls,hkb_fit_receipt_bytes=a.receipt_bytes,fit_ms=a.fit_ms,
                    current_calls=row.hkb_calls,current_inspected=row.hkb_inspected,current_refit_ms=row.refit_ms,map_bytes=proof.model.map_bytes,audit_calls=audit.hkb_calls,
                    audit_bytes=audit.receipt_bytes,prediction_commitment=commit,execution_permitted=False))
            assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.cycle-sync-hkb.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
