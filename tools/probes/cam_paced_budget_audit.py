"""Receipt-only recheck of paced native displacement and frozen support witnesses."""
from __future__ import annotations
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np


def audit_pace(record):
    train=record['training'];credit=train['credit_receipts']
    slots={(r['pair_index'],r['position']):(i,r) for i,r in enumerate(credit,1)}
    if len(slots)!=len(credit) or tuple(slots)!=tuple(sorted(slots)):
        raise ValueError('Nonunique or nonchronological declared credits')
    rows=[];last=0;prior=0.
    for r in train['axis']['rows']:
        ordinal,c=slots[(r['pair_index'],r['position'])]
        cap=2.*(ordinal/len(credit))
        if (ordinal<=last or not c['updated'] or not c['native_event'] or c['raw_logits_sha256']!=r['raw_logits_sha256']
            or r['pace_ordinal']!=ordinal or r['pace_total']!=len(credit)
            or not math.isclose(r['pace_radius'],cap,abs_tol=1e-12,rel_tol=0.)
            or not math.isclose(r['prior_displacement'],prior,abs_tol=1e-10,rel_tol=0.)
            or not r['pace_radius_met'] or not r['wave_radius_met'] or not r['protected_drift_met'] or not r['step_cap_met']
            or r['final_displacement']>cap or r['applied_norm']>r['native_requested_norm']
            or r['protected_drift']>1e-5):
            raise ValueError('Invalid paced native receipt')
        last=ordinal;prior=r['final_displacement']
        rows.append(dict(ordinal=ordinal,physical_tick=c['physical_tick_ids'][-1],radius=cap,final_displacement=prior,applied_norm=r['applied_norm']))
    if len(rows)!=sum(c['updated'] for c in credit):raise ValueError('Missing actual update receipt')
    return dict(declared=len(credit),updates=len(rows),rows=rows)


def audit_geometry(geometry,observed,Q):
    """Verify support from stored observed TRAIN vectors and origin margins.

    This rechecks aggregation and numerical support, not independently
    reconstructing the origin projector; the recorded origin margins were
    computed from the exact old wave origin during the experiment.
    """
    lookup={r['pair_id']:r for r in observed if r['group']=='train'}
    rows=[r for r in geometry['rows'] if r['eventful']]
    if len(rows)!=geometry['observed_rows']:raise ValueError('Geometry coverage mismatch')
    if not rows:return dict(observed=0)
    X=np.stack([lookup[r['pair_id']]['observed_train_reads'][r['side']] for r in rows])
    # Use token IDs as compact column keys; only column identity matters.
    keys=sorted({lookup[r['pair_id']]['cont_token_id'] for r in rows})
    labels={k:i+1 for i,k in enumerate(keys)}
    e=0;d=np.asarray([.05-r['origin_margin'] for r in rows])
    result=dict(observed=len(rows))
    for mode in ('protected','unprotected'):
        record=geometry[mode]['witness'];check=geometry[mode]['rechecked'];w=record['witness'];lam=np.asarray(w['lambda'])
        if (lam.shape!=(len(rows),) or np.any(lam<0) or not np.isclose(lam.sum(),1,atol=1e-12,rtol=0.)
            or not np.isclose(w['raw_gap'],check['witness']['raw_gap'],rtol=0.,atol=1e-10)):raise ValueError('Invalid simplex recheck')
        G=np.zeros((X.shape[1],1+len(keys)))
        for x,r,l in zip(X,rows,lam,strict=True):
            c=labels[lookup[r['pair_id']]['cont_token_id']]
            y,z=(e,c) if r['side']=='stop' else (c,e)
            G[:,y]+=l*x;G[:,z]-=l*x
        supports=[2*np.linalg.norm(G)]
        if mode=='protected' and Q.shape[1]:
            qg=Q.T@G;supports.append(2*np.linalg.norm(G-Q@qg)+1e-5*np.linalg.norm(qg))
        gap=float(lam@d-min(supports))
        if not math.isclose(gap,w['raw_gap'],abs_tol=1e-9,rel_tol=0.):
            raise ValueError('Frozen support did not independently reproduce')
        if (gap>record['numerical_tolerance'])!=(record['status']=='NUMERICAL_INFEASIBILITY_WITNESS'):
            raise ValueError('Frozen support classification differs')
        result[mode]=dict(raw_gap=gap,guard=record['numerical_tolerance'],status=record['status'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    result=[]
    for f in raw['fixtures']:
        Q=np.asarray(f['baseline']['calibration']['basis'])
        origin=audit_geometry(f['origin_geometry'],f['baseline']['conditional'],Q)
        arms={}
        for name,arm in f['arms'].items():
            arms[name]=dict(pace=audit_pace(arm) if name.endswith('paced') or name.endswith('paced_rotated') else None,
                            geometry=audit_geometry(arm['post_geometry'],arm['evaluation']['conditional'],Q))
        result.append(dict(seed=f['seed'],origin=origin,arms=arms))
    with a.out.open('x',encoding='utf-8') as f:json.dump(dict(status='RECEIPT_PACING_AND_SUPPORT_RECHECKED_NOT_ACCEPTED',fixtures=result),f,indent=2,allow_nan=False)
    print([(r['seed'],r['origin'],{k:v['geometry'] for k,v in r['arms'].items()}) for r in result])
if __name__=='__main__':main()
