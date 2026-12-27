"""Receipt-only physical identity, protection span and temporal cap audit."""
from __future__ import annotations
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
from tools.probes.cam_paced_budget_audit import audit_geometry,audit_pace


def audit(f):
    cal=f['baseline']['calibration'];Q=np.asarray(cal['temporal_basis']);X=np.asarray(cal['old_temporal_vector_rows'])
    if Q.ndim!=2 or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-9,rtol=0):raise ValueError('Bad old temporal basis')
    span_error=float(np.linalg.norm(X-X@Q@Q.T))
    if span_error>1e-9*max(1.,float(np.linalg.norm(X))):raise ValueError('Old vector rows not protected')
    result={}
    for name,a in f['arms'].items():
        t=a['training'];rows=t['temporal']['rows'];credits=t['credit_receipts'];phys=t['physical_receipts']
        if len(credits)!=len(phys):raise ValueError('Physical manifest mismatch')
        last=0;summary=[]
        for r in rows:
            i=r['ordinal'];c=credits[i-1];p=phys[i-1];m=r['source_mask'];cap=2*i/len(credits)
            if (i<=last or r['total']!=len(credits) or (r['pair_index'],r['position'])!=(c['pair_index'],c['position'])
                or not c['updated'] or not c['native_event'] or not c['error_observed'] or not p['updated']
                or r['raw_logits_sha256']!=c['raw_logits_sha256'] or r['physical_tick_ids']!=c['physical_tick_ids'] or r['physical_tick_ids']!=p['frame_tick_ids']
                or m!=[n>0 for n in p['fresh_winners_by_tick']] or not any(m)
                or r['eventful_ticks']!=sum(m) or r['history_eligible_ticks']!=sum(v and any(m[:k]) for k,v in enumerate(m))
                or not math.isclose(r['radius'],cap,abs_tol=1e-12,rel_tol=0.)
                or not r['step_cap_met'] or not r['radius_met'] or not r['protected_drift_met']
                or r['applied_norm']>r['native_requested_norm'] or r['final_displacement']>cap or r['protected_drift']>1e-5
                or r['true_aux_norm']>.5*r['native_requested_norm']+1e-12
                or (not r['history_eligible_ticks'] and r['chosen_aux_norm']>1e-12)
                or (name=='instant' and r['chosen_aux_norm']!=0.)
                or (name=='rotated' and r['null_available'] and (not math.isclose(r['true_aux_norm'],r['chosen_aux_norm'],abs_tol=1e-10,rel_tol=1e-8) or abs(r['true_chosen_dot'])>1e-10))):
                raise ValueError('Broken temporal eligibility receipt')
            last=i;summary.append(dict(ordinal=i,ticks=r['physical_tick_ids'],eventful=r['eventful_ticks'],history_eligible=r['history_eligible_ticks'],aux_norm=r['chosen_aux_norm'],final_displacement=r['final_displacement']))
        if len(rows)!=sum(c['updated'] for c in credits):raise ValueError('Missing temporal updates')
        result[name]=dict(rows=summary,projector=audit_pace(a),geometry=audit_geometry(a['post_geometry'],a['evaluation']['conditional'],np.asarray(cal['basis'])))
    return dict(seed=f['seed'],old_temporal_rank=Q.shape[1],old_temporal_span_residual=span_error,arms=result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    result=[audit(f) for f in raw['fixtures']]
    with a.out.open('x',encoding='utf-8') as f:json.dump(dict(status='PHYSICAL_TEMPORAL_RECEIPTS_RECHECKED_NOT_ACCEPTED',fixtures=result),f,indent=2,allow_nan=False)
    print([(r['seed'],r['old_temporal_rank'],r['old_temporal_span_residual'],{a:len(v['rows']) for a,v in r['arms'].items()}) for r in result])
if __name__=='__main__':main()
