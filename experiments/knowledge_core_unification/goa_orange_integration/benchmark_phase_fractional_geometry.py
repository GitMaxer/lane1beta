"""Actual held FPE descriptor ranking after rational transform."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA
from .phase_arc_geometry import phase_cell,exact_phase,resonance_bounds,strict_rank,TAU
from .phase_fractional_geometry import fractional_wrapped_branches,branch_resonance,lifted_phase_cell,uniform_lifted_cell,fractional_lifted_arc

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((25621,25623,25631,25633,25639,25643),(2,4,5,7,9,10)):
        rng=np.random.default_rng(seed);people=rng.permutation(np.arange(1,11));F=np.isin(actor,people[:5])&(activity!=omitted)
        z=(data-data[F].mean(0))/np.maximum(data[F].std(0),1e-8)
        phase=z@(rng.normal(size=(z.shape[1],256))*.15/np.sqrt(z.shape[1]))
        for person in people[7:]:
            ids=np.flatnonzero(actor==person);mr=np.random.default_rng(seed+int(person)*101)
            for trial in range(16):
                qid,a,b=mr.choice(ids,3,replace=False)
                for d in (32,128,256):
                    q=phase[qid,:d];x=phase[a,:d];y=phase[b,:d]
                    for num,den in ((1,2),(3,2),(-1,3)):
                        ratio=num/den;qa=exact_phase(q*ratio)
                        sx=float(np.mean(np.cos(TAU*(q-x)*ratio)));sy=float(np.mean(np.cos(TAU*(q-y)*ratio)))
                        truth=1 if sx>sy+1e-10 else -1 if sy>sx+1e-10 else 0
                        for bit in (4,8):
                            for mode in ('wrapped','lifted','uniform_lifted'):
                                t=perf_counter();refused=0
                                if mode=='wrapped':
                                    k=np.full(d,bit+4);rx=branch_resonance(qa,fractional_wrapped_branches(phase_cell(x,k),num,den));ry=branch_resonance(qa,fractional_wrapped_branches(phase_cell(y,k),num,den))
                                elif ((x<-8)|(x>=8)|(y<-8)|(y>=8)).any():refused=1;rx=ry=None
                                else:
                                    f=lifted_phase_cell if mode=='lifted'else uniform_lifted_cell
                                    rx=resonance_bounds(qa,fractional_lifted_arc(f(x,bit,4),num,den));ry=resonance_bounds(qa,fractional_lifted_arc(f(y,bit,4),num,den))
                                dt=(perf_counter()-t)*1000;rank=0 if refused else strict_rank(rx,ry)
                                if not refused:assert rx.lower<=sx<=rx.upper and ry.lower<=sy<=ry.upper and (rank==0 or rank==truth),(seed,person,trial,d,num,den,bit,mode)
                                key=f'{2*d}/{num}_{den}/{bit+4}/{mode}'
                                row=summary.setdefault(key,dict(n=0,strict=0,unknown=0,refused=0,logical_bits=d*(bit+4),width=0.,ms=0.,by_seed={}))
                                sr=row['by_seed'].setdefault(str(seed),dict(n=0,strict=0,unknown=0,refused=0))
                                for rr in (row,sr):rr['n']+=1;rr['strict']+=int(rank!=0);rr['unknown']+=int(rank==0);rr['refused']+=refused
                                row['width']+=2. if refused else (rx.upper-rx.lower+ry.upper-ry.lower)/2;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual held sensor descriptors, experimental FPE rational transforms, exact unwrapped feature-kernel oracle. Winding qualified by observed unwrapped phases within declared range; no authority or native result.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
