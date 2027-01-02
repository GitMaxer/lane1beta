"""Actual held FPE descriptor top-k, packed code tiers and exact source fallback."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA
from .phase_resonance_screen import build_phase_archive,exact_phase_screen
from .phase_arc_geometry import TAU

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={};builds=[]
    for seed,omitted in zip((26021,26023,26029,26031,26037,26041),(1,3,6,8,11,12)):
        rng=np.random.default_rng(seed);people=rng.permutation(np.arange(1,11));F=np.isin(actor,people[:5])&(activity!=omitted)
        z=(data-data[F].mean(0))/np.maximum(data[F].std(0),1e-8)
        phase=np.remainder(z@(rng.normal(size=(z.shape[1],256))*.15/np.sqrt(z.shape[1])),1.)
        bank=np.flatnonzero(np.isin(actor,people[7:9]));queries=rng.choice(np.flatnonzero(actor==people[9]),8,replace=False)
        for d in (32,128,256):
            p=phase[bank,:d];archives={}
            for mode in ('phase','box','circle_box'):
                t=perf_counter();a=build_phase_archive(p,mode);dt=(perf_counter()-t)*1000;archives[mode]=a
                builds.append(dict(seed=seed,dim=2*d,mode=mode,rows=len(p),retained_code_bytes=a.numeric_nbytes,exact_source_bytes=p.nbytes,ms=dt))
            for qi in queries:
                q=phase[qi,:d];t=perf_counter();full=np.mean(np.cos(TAU*(p-q[None])),axis=-1);order=np.lexsort((np.arange(len(p)),-full))[:5];direct_ms=(perf_counter()-t)*1000
                for mode,a in archives.items():
                    for tier in (1,2,3):
                        t=perf_counter();r=exact_phase_screen(a,q,lambda ids:p[list(ids)],source_sha=a.source_sha,k=5,max_tiers=tier);dt=(perf_counter()-t)*1000
                        assert r.indices==tuple(order) and r.scores==tuple(full[order]),(seed,d,qi,mode,tier)
                        key=f'{2*d}/{mode}/{tier}'
                        row=summary.setdefault(key,dict(n=0,exact_rows=0,full_rows=0,packed_bytes=0,verification_bytes=0,exact_bytes=0,full_exact_bytes=0,ms=0.,full_ms=0.,by_seed={}))
                        sr=row['by_seed'].setdefault(str(seed),dict(n=0,exact_rows=0,packed_bytes=0,verification_bytes=0,exact_bytes=0,ms=0.,full_ms=0.))
                        for rr in (row,sr):rr['n']+=1;rr['exact_rows']+=r.exact_rows;rr['packed_bytes']+=r.packed_bytes;rr['verification_bytes']+=r.verification_bytes;rr['exact_bytes']+=r.exact_bytes;rr['ms']+=dt;rr['full_ms']+=direct_ms
                        row['full_rows']+=len(p);row['full_exact_bytes']+=p.nbytes
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,builds=builds,caveat='Actual held sensor descriptor FPE, frozen local exact source callback and packed prefix archive. Exact top-k identities/scores, no HKB source authority or native benefit. Actual selected rows/packed bytes accessed, not process RSS or disk I/O.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
