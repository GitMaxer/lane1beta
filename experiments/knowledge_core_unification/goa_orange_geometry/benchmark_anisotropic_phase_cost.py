"""Fixed GEO32 held inventory CPU audit; no model/precision selection."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .benchmark_cross_view_residual_metric import source_poison
from .cross_view_residual_metric import triplets,deltas
from .adaptive_fpe_spectral import bank,finite_distance
from .benchmark_anisotropic_phase_precision import phase_rows
from .anisotropic_phase_precision import exact,codes,read_bounds,aggregate,pack,unpack

def timing(fn,n=5):
    q=[];v=None
    for _ in range(n):
        t=time.perf_counter();v=fn();q.append((time.perf_counter()-t)*1e3)
    return float(np.median(q)),v

def audit(cohort,prior):
    if prior['cohort']!=COHORT_SHA or prior['source']!=PAMAP2_SHA:raise ValueError('fixed source inventory')
    rows=[]
    for p in prior['panels']:
        hm=np.isin(cohort.actor,p['held'])
        for target,c in enumerate(p['contexts']):
            h=source_poison(cohort.current[hm],cohort.actor[hm],cohort.activity[hm],cohort.start[hm],target);T,g=triplets(h,128,p['seed']+27)
            if T.tolist()!=c['held_triples']or h.digest!=c['held_digest']:raise ValueError('exact held source replay')
            sc=np.array(c['source_scales']);a,b=deltas(h,T,sc)
            for dim,roles in c['fit_records'].items():
                for role,f in enumerate(roles):
                    omega=bank('random',int(dim)//2,f['bank_seed'])/f['h']
                    prep,(q,x,y)=timing(lambda:phase_rows(h,T,sc,role,omega))
                    exact_ms,(ra,rb)=timing(lambda:(exact(q,x),exact(q,y)))
                    direct_ms,(da,db)=timing(lambda:(finite_distance(a[:,role],omega),finite_distance(b[:,role],omega)))
                    er=float(max(np.max(abs(2-2*ra-da)),np.max(abs(2-2*rb-db))))
                    if er>1e-10:raise AssertionError('exact direct FPE cost replay')
                    m=len(omega);out={}
                    for mode in ('uniform','learned_margin'):
                        k=np.array(f['allocations']['3'][mode],np.int64)
                        enc,(ca,cb)=timing(lambda:(codes(x,k),codes(y,k)))
                        read,(al,ah,bl,bh)=timing(lambda:(*aggregate(*read_bounds(q,ca,k)),*aggregate(*read_bounds(q,cb,k))))
                        if np.any((al>ra)|(ah<ra)|(bl>rb)|(bh<rb)):raise AssertionError('prepared bound escape')
                        raw=[pack(v,k)for v in ca[:16]]
                        if not all(np.array_equal(unpack(v,k),c0)for v,c0 in zip(raw,ca[:16])):raise AssertionError('packed prepared code parity')
                        out[mode]=dict(encode_ms=enc,prepared_read_ms=read,code_array_bytes_per_candidate=int(ca[0].nbytes),packed_bytes_per_candidate=len(raw[0]),packed_parity=len(raw))
                    rows.append(dict(seed=p['seed'],dim=int(dim),role=role,target=target,triplets=len(T),source_windows=len(h.actors),
                       exact_phase_bytes_per_candidate=m*8,exact_feature_bytes_per_candidate=2*m*8,original_descriptor_bytes_per_candidate=48,
                       frequency_bank_bytes=omega.nbytes,phase_prep_ms=prep,exact_phase_pair_ms=exact_ms,exact_raw_pair_ms=direct_ms,exact_distance_parity=er,modes=out))
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument('--cohort',required=True);a.add_argument('--result',required=True);a.add_argument('--out',required=True);args=a.parse_args()
    p=read_cohorts(args.cohort,COHORT_SHA)['pamap2'];prior=json.loads(Path(args.result).read_text())
    rows=audit(p,prior);Path(args.out).write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
if __name__=='__main__':main()
