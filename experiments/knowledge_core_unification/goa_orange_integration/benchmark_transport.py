"""G03: HAPT trajectories in deliberately transformed noisy local charts.

Maps are fitted on disjoint participant subsets; independent CAL and HELD.
Frame changes and injected corruption are synthetic interventions on real
physical vectors. No graph exploration or assumption of global HKB geometry.
"""
import argparse,json
from pathlib import Path
from statistics import median
import numpy as np
from .region import SourcePin
from .transport import Transport,compose,agreement
from .group_calibration import calibrate_group_max
from .benchmark_hapt_region import physical,PAIRS
from ..orange_spatial_atlas.benchmark_hapt_atlas import load


def fit(x,y,start,end,pin):
    xx=x-x.mean(0); yy=y-y.mean(0)
    u,_,vh=np.linalg.svd(xx.T@yy,full_matrices=False)
    r=(u@vh).T
    return Transport('HAPT','test-local-flat-chart',start,end,r,y.mean(0)-r@x.mean(0),(pin,))


def run(path):
    events,users=load(path); rows=[]
    X=np.stack([v for u in users for a in PAIRS for v in physical(events[u,a])]); G=np.array([u for u in users for a in PAIRS for _ in range(2)])
    for seed in (7109,8123,9337,9901):
        rng=np.random.default_rng(seed); perm=rng.permutation(users)
        idx=[np.flatnonzero(np.isin(G,g)) for g in (perm[:4],perm[4:8],perm[8:12],perm[12:19],perm[19:])]
        for noise in (.01,.04,.12):
            charts={}
            for k in ('A','B','C'):
                r,_=np.linalg.qr(rng.normal(size=(3,3))); t=rng.normal(size=3)
                charts[k]=X@r.T+t+rng.normal(scale=noise,size=X.shape)
            sources={f'fit-{i}':'1' for i in range(3)}
            ab,bc,ac=[fit(charts[a][idx[i]],charts[b][idx[i]],a,b,SourcePin(f'fit-{i}','1')) for i,(a,b) in enumerate((('A','B'),('B','C'),('A','C')))]
            via=compose([ab,bc]); a=charts['A']; c=charts['C']
            calerr,_=agreement(via,ac,a[idx[3]],versions=sources,tolerance=0.)
            t=calibrate_group_max(calerr,[int(x)for x in G[idx[3]]],.25)
            assert t.informative
            h=idx[4]
            err,agree=agreement(via,ac,a[h],versions=sources,tolerance=t.value)
            # Controlled corruption of B->C only, independent of held answers.
            theta=.3; rot=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
            bcf=Transport(bc.scope,bc.context,bc.start,bc.end,rot@bc.rotation,bc.shift,(SourcePin('fit-1','1'),))
            faulty=compose([ab,bcf]); ferr,fagree=agreement(faulty,ac,a[h],versions=sources,tolerance=t.value)
            base=via.apply(a[h],versions=sources);direct=ac.apply(a[h],versions=sources)
            noflag_groups=sum(bool(agree[G[h]==g].all())for g in set(G[h]))
            detected_groups=sum(bool((~fagree[G[h]==g]).any())for g in set(G[h]))
            rows.append(dict(seed=seed,noise=noise,n=len(h),groups=len(set(G[h])),clean_flags=int((~agree).sum()),clean_groups_unflagged=noflag_groups,fault_flags=int((~fagree).sum()),fault_groups_detected=detected_groups,clean_mean_disagreement=float(err.mean()),fault_mean_disagreement=float(ferr.mean()),threshold=t.value,via_rmse=float(np.sqrt(np.mean((base-c[h])**2))),direct_rmse=float(np.sqrt(np.mean((direct-c[h])**2))),model_arrays_bytes_per_map=ab.rotation.nbytes+ab.shift.nbytes,via_fit_groups=8,direct_fit_groups=4,additional_hkb_reads=0))
    summary={k:sum(r[k]for r in rows)for k in ('n','groups','clean_flags','clean_groups_unflagged','fault_flags','fault_groups_detected')}
    summary.update({k:median(r[k]for r in rows)for k in ('via_rmse','direct_rmse','clean_mean_disagreement','fault_mean_disagreement')})
    return dict(source='https://doi.org/10.24432/C54G7M',participants=len(users),caveat='Deliberate rigid chart+noise interventions on real HAPT gravity descriptors. Two-hop route uses two maps (8 FIT subjects), direct uses one (4 FIT). Disagreement check jointly uses all 12 FIT subjects, not an equal-cost improvement claim. No native/HKB I/O. Group coverage calibration assumes same clean regime, fault injected only for diagnostics; cannot equate agreement with truth.',summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
