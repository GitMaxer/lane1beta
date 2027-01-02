"""G02: participant-block candidate sets; held pair is an OOD diagnostic."""
import argparse,json
from pathlib import Path
import numpy as np
from .group_calibration import calibrate_group_max,candidate_set,singleton_roles
from .benchmark_hapt_region import PAIRS,POSTURES,physical,fit,scores
from ..orange_spatial_atlas.benchmark_hapt_atlas import load


def run(path):
    events,users=load(path); rows=[]
    label_index={p:i for i,p in enumerate(POSTURES)}
    for seed in (6197,7237,8657,9973):
        rng=np.random.default_rng(seed); perm=rng.permutation(users)
        ids=(set(perm[:12]),set(perm[12:19]),set(perm[19:]))
        for hold in PAIRS:
            data=[]
            for i,group in enumerate(ids):
                d=[(physical(events[u,a]),PAIRS[a],a,int(u)) for u in sorted(group) for a in PAIRS if i==2 or a!=hold]
                data.append((np.stack([v[0]for v in d]),np.array([v[1]for v in d]),np.array([v[2]for v in d]),np.array([v[3]for v in d])))
            (f,fy,_,_),(c,cy,_,cg),(h,hy,ha,hg)=data
            fit_model=fit(f.reshape(-1,3),fy.ravel())
            ci=np.vectorize(label_index.__getitem__)(cy); hi=np.vectorize(label_index.__getitem__)(hy)
            for method in ('box','ellipsoid'):
                cs=scores(c,fit_model,method); hs=scores(h,fit_model,method)
                truth=np.take_along_axis(cs,ci[...,None],axis=-1)[...,0].max(1)
                for alpha in (.10,.125,.25,.5):
                    t=calibrate_group_max(truth,[int(g) for g in cg],alpha)
                    mask=candidate_set(hs,t); covered=np.take_along_axis(mask,hi[...,None],axis=-1)[...,0].all(1)
                    vals,unique=singleton_roles(mask,POSTURES); correct=(vals==hy).all(1)
                    for name,keep in [('unseen_pair',ha==hold),('seen_pairs',ha!=hold)]:
                        group_covered=sum(bool(covered[(hg==g)&keep].all())for g in set(hg))
                        rows.append(dict(seed=seed,held=hold,method=method,alpha=alpha,panel=name,n=int(keep.sum()),covered=int((covered&keep).sum()),groups=len(set(hg)),all_group_covered=group_covered,singleton=int((unique&keep).sum()),singleton_correct=int((unique&correct&keep).sum()),singleton_errors=int((unique&~correct&keep).sum()),threshold=t.value if t.informative else None,calibration_groups=t.groups,calibration_rank=t.rank))
    summary={}
    for method in ('box','ellipsoid'):
        for alpha in (.10,.125,.25,.5):
            for panel in ('unseen_pair','seen_pairs'):
                key=f'{method}/{alpha}/{panel}'
                rr=[r for r in rows if (r['method'],r['alpha'],r['panel'])==(method,alpha,panel)]
                summary[key]={k:sum(r[k]for r in rr)for k in ('n','covered','groups','all_group_covered','singleton','singleton_correct','singleton_errors')}
    return dict(source='https://doi.org/10.24432/C54G7M',participants=len(users),caveat='Finite-sample split-conformal rank assumes exchangeable participant groups with identical observed role-pair regime. Seen pairs meet the designed regime; withheld pair is OOD diagnostic only. Group coverage is not singleton precision. No HKB/native semantic result. Groups reused across seeds; counts are not independent samples.',summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
