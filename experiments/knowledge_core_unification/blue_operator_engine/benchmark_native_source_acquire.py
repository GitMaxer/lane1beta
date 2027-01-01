"""Actual native HMT source geometry, synthetic observed transition laws.
No physical tick, no natural-language learning claim. FIT/CAL/HELD token
banks are disjoint; owners also distinct across seeds.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from ziwago.core.harmonic_microzones import compile_native_tokens
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_zone_activation.fast import WalshGeometry
from .learn_phase import acquire,relative_error
from .phasors import PhasePermutation,fit_phase_permutation,unpack_real

def run(seed,ids,assets):
    rng=np.random.default_rng(seed+300)
    core=make_core(seed,assets)
    before=int(core.chemistry.tick)
    try:table=compile_native_tokens(core.vsa_encoder,tuple(map(int,ids)),dtype=np.float64)
    finally:
        after=int(core.chemistry.tick);core.close()
    if before!=after:raise RuntimeError('source extraction advanced clock')
    vectors=unit(table.flat)
    # Distinct token IDs in each split, role inputs sampled without reuse.
    # Per chart each role draws its own disjoint 96-token group.
    data=vectors.reshape(3,96,64);rows=[]
    for mode,G in [('qr',Geometry),('walsh',WalshGeometry)]:
        geo=G(seed+700)
        frames=np.stack([geo.frame(data[:,i],'factorized').h for i in range(96)])
        fields=np.split(frames,[24,48],axis=1)
        for role,field in enumerate(fields):
            x=unpack_real(field);d=x.shape[1]
            def sample(k):return (rng.normal(size=(k,d))+1j*rng.normal(size=(k,d)))/np.sqrt(2*d)
            ops=[PhasePermutation(rng.permutation(d),rng.uniform(-np.pi,np.pi,d)) for _ in range(2)]
            U=np.linalg.qr(sample(d))[0]
            for law in ('monomial','dense'):
                funcs=[ops[0].apply if law=='monomial' else lambda a:a@U,ops[1].apply]
                for n in (4,8,16,32):
                    fit=x[:n];cal=x[32:64];held=x[64:96]
                    for noise in (0.,.05,.15):
                        candidates=[];controls=[]
                        for fn in funcs:
                            y=fn(fit)+noise*sample(n);cy=fn(cal)
                            a=acquire(fit,y,cal,cy)
                            phase=fit_phase_permutation(fit,y,np.arange(d))
                            w=np.linalg.solve(fit.conj().T@fit+1e-3*np.eye(d),fit.conj().T@y)
                            candidates.append(a);controls.append((phase,w))
                        target=funcs[1](funcs[0](held))
                        a,b=candidates
                        rec=dict(mode=mode,role=role,law=law,n=n,noise=noise,d=d,rank=int(np.linalg.matrix_rank(fit)),
                                 fit_condition=float(np.linalg.cond(fit)),status=[a.status,b.status],
                                 assignment_gap=[a.assignment_gap,b.assignment_gap],cal_error=[a.calibration_error,b.calibration_error],
                                 dense_error=relative_error(target,held@controls[0][1]@controls[1][1]),
                                 phase_error=relative_error(target,controls[1][0].apply(controls[0][0].apply(held))))
                        if a.operator and b.operator:
                            c=a.operator.then(b.operator);pred=c.apply(held)
                            rec.update(learned_error=relative_error(target,pred),
                                perm_match=[int(np.sum(a.operator.permutation==ops[0].permutation)),int(np.sum(b.operator.permutation==ops[1].permutation))],
                                inverse_error=relative_error(held,c.inverse().apply(pred)))
                        rows.append(rec)
    return dict(seed=seed,ids=ids.tolist(),source_sha=sha256(table.bins.tobytes()).hexdigest(),physical_ticks=after-before,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
    seeds=(13337,13339,13367,13381,13397,13411)
    banks=np.random.default_rng(13331).permutation(np.arange(32,50256))[:len(seeds)*288].reshape(-1,288)
    rows=[run(s,ids,a.assets) for s,ids in zip(seeds,banks)]
    out=Path(__file__).with_name('native_source_acquire_evidence.json.xz')
    out.write_bytes(lzma.compress(json.dumps(rows,allow_nan=False).encode()))
    allrows=[r for g in rows for r in g['rows']]
    for law in ('monomial','dense'):
      for n in (4,8,16,32):
        for noise in (0.,.05,.15):
            g=[r for r in allrows if r['law']==law and r['n']==n and r['noise']==noise]
            q=[r for r in g if 'learned_error' in r]
            print(law,n,noise,len(q),'/',len(g),'learned',round(float(np.median([r['learned_error'] for r in q])),4) if q else None,
                  'dense',round(float(np.median([r['dense_error'] for r in g])),4))
if __name__=='__main__':main()
