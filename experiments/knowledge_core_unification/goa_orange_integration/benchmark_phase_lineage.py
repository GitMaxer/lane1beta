"""Actual held descriptor FPE, shared local context vs independent arcs."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA
from .phase_arc_geometry import phase_cell,exact_phase,resonance_bounds,strict_rank,bind_arcs,TAU
from .phase_lineage import PhaseBindingScope

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((25521,25523,25529,25531,25537,25541),(1,3,6,8,11,12)):
        rng=np.random.default_rng(seed);people=rng.permutation(np.arange(1,11));F=np.isin(actor,people[:5])&(activity!=omitted)
        z=(data-data[F].mean(0))/np.maximum(data[F].std(0),1e-8)
        phase=z@(rng.normal(size=(z.shape[1],256))*.15/np.sqrt(z.shape[1]))
        for person in people[7:]:
            ids=np.flatnonzero(actor==person);mr=np.random.default_rng(seed+int(person)*101)
            for trial in range(16):
                qid,a,b,c=mr.choice(ids,4,replace=False)
                for d in (32,128,256):
                    q=phase[qid,:d];x=phase[a,:d];y=phase[b,:d];ctx=phase[c,:d]
                    sx=float(np.mean(np.cos(TAU*(q-x))));sy=float(np.mean(np.cos(TAU*(q-y))))
                    truth=1 if sx>sy+1e-10 else -1 if sy>sx+1e-10 else 0
                    for bit in (4,8):
                        kk=np.full(d,bit);qa=exact_phase(q);xa=phase_cell(x,kk);ya=phase_cell(y,kk);ca=phase_cell(ctx,kk)
                        for mode in ('direct','independent','shared'):
                            start=perf_counter()
                            if mode=='direct':rx=resonance_bounds(qa,xa);ry=resonance_bounds(qa,ya)
                            elif mode=='independent':
                                qq=bind_arcs(qa,ca);rx=resonance_bounds(qq,bind_arcs(xa,ca));ry=resonance_bounds(qq,bind_arcs(ya,ca))
                            else:
                                s=PhaseBindingScope('local-basis',d)
                                q0,x0,y0,ct=(s.atom(s.observe(v,l))for v,l in ((qa,'q'),(xa,'a'),(ya,'b'),(ca,'context')))
                                qq=s.bind(q0,ct);rx=s.resonance(qq,s.bind(x0,ct));ry=s.resonance(qq,s.bind(y0,ct))
                            rank=strict_rank(rx,ry);dt=(perf_counter()-start)*1000
                            assert rx.lower<=sx<=rx.upper and ry.lower<=sy<=ry.upper and (rank==0 or rank==truth)
                            row=summary.setdefault(f'{2*d}/{bit}/{mode}',dict(n=0,strict=0,unknown=0,width=0.,ms=0.,unique_candidate_context_bits=3*d*bit,by_seed={}))
                            sr=row['by_seed'].setdefault(str(seed),dict(n=0,strict=0,unknown=0))
                            for rr in (row,sr):rr['n']+=1;rr['strict']+=int(rank!=0);rr['unknown']+=int(rank==0)
                            row['width']+=(rx.upper-rx.lower+ry.upper-ry.lower)/2;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual held sensor descriptors, experimental FPE. Same deliberately reused local context atom, independent vs lineage-aware bounds, direct no-context control. No semantic/native or HKB source authority.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
