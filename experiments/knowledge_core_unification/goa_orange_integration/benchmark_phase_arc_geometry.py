"""Actual held accelerometer descriptors, experimental FPE intrinsic arcs."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA
from .phase_arc_geometry import phase_cell,exact_phase,resonance_bounds,strict_rank,cartesian_box_bounds,circle_box_bounds,TAU

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((25321,25327,25331,25333,25339,25343),(2,4,5,7,9,10)):
        rng=np.random.default_rng(seed);people=rng.permutation(np.arange(1,11));F=np.isin(actor,people[:5])&(activity!=omitted)
        z=(data-data[F].mean(0))/np.maximum(data[F].std(0),1e-8)
        freq=rng.normal(size=(z.shape[1],256))*.15/np.sqrt(z.shape[1]);phase=z@freq
        for person in people[7:]:
            ids=np.flatnonzero(actor==person);mr=np.random.default_rng(seed+int(person)*101)
            for trial in range(16):
                qid,a,b,c=mr.choice(ids,4,replace=False)
                for d in (32,128,256):
                    q=phase[qid,:d];x=phase[a,:d];y=phase[b,:d];ctx=phase[c,:d]
                    for context in ('direct','rotated'):
                        qq=q if context=='direct'else q+ctx
                        xx=x if context=='direct'else x+ctx;yy=y if context=='direct'else y+ctx
                        sx=float(np.mean(np.cos(TAU*(qq-xx))));sy=float(np.mean(np.cos(TAU*(qq-yy))))
                        truth=1 if sx>sy+1e-10 else -1 if sy>sx+1e-10 else 0
                        for precision in (2,4,8):
                            for mode in ('phase','box','circle_box'):
                                t=perf_counter()
                                if mode=='phase':
                                    qa=exact_phase(qq);rx=resonance_bounds(qa,phase_cell(xx,np.full(d,precision)));ry=resonance_bounds(qa,phase_cell(yy,np.full(d,precision)))
                                else:
                                    f=cartesian_box_bounds if mode=='box'else circle_box_bounds
                                    rx=f(qq,xx,precision//2);ry=f(qq,yy,precision//2)
                                ranking=strict_rank(rx,ry);dt=(perf_counter()-t)*1000
                                assert rx.lower<=sx<=rx.upper and ry.lower<=sy<=ry.upper and (ranking==0 or ranking==truth),(seed,person,trial,d,context,precision,mode)
                                key=f'{2*d}/{context}/{precision}/{mode}'
                                row=summary.setdefault(key,dict(n=0,strict=0,unknown=0,bits=d*precision,width=0.,ms=0.,by_seed={}))
                                sr=row['by_seed'].setdefault(str(seed),dict(n=0,strict=0,unknown=0))
                                for rr in (row,sr):rr['n']+=1;rr['strict']+=int(ranking!=0);rr['unknown']+=int(ranking==0)
                                row['width']+=(rx.upper-rx.lower+ry.upper-ry.lower)/2;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual held sensor descriptors, fixed experimental FPE random features. Strict rank only relative to full phase kernel, not real target truth/semantic/native. Code bits logical, metadata excluded.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
