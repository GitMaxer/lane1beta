"""G150 shared pair proof for actual calibrated rank sets."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_bounds import bound_partition_joint
from .partition_rank_set import lift_shared_partition_rank_set
from .candidate_set_calibration import fit_candidate_set,apply_candidate_set
from .interval_candidate_set import lift_candidate_set
from .benchmark_contrastive_wisdm import inventories

def run(root,meta,pinned):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    w=weight(S['fit_g']);xm,xs=standard(S['fit_x'],w);ym,ys=standard(target('fit'),w)
    X=(S['held_x']-xm)/xs;Y=(target('held')-ym)/ys;D=X.shape[1];m=pinned
    model=PartitionLocalMetric(meta['source'],meta['target'],D,tuple(m['parameters']),m['reg'],m['steps'],m['converged'])
    Xcal=(S['cal_x']-xm)/xs;Ycal=(target('cal')-ym)/ys;mask=np.ones(len(Xcal),bool)
    fn=lambda x,y:model.score(x,y,source_view=meta['source'],target_view=meta['target'])
    C,*_=inventories(fn,Xcal,Ycal,S['cal_g'],mask,mask,meta['seed'],'cal')
    proof=fit_candidate_set(C,mode='rank')
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known);y=Y[ids];n=len(y)
        for q in ids[:3]:
            x=X[q];scores=model.score(x[None],y,source_view=meta['source'],target_view=meta['target'])[0];winner=int(np.argmin(scores));true=int(np.flatnonzero(ids==q)[0]);gaps=scores[:,None]-scores[None,:]
            names=tuple(str(j)for j in range(n));exact=apply_candidate_set(proof,candidates=names,distances=tuple(map(float,scores))).candidates
            def box(v,width):
                return (v.copy(),v.copy())if not width else(np.nextafter(np.floor(v/width)*width,-np.inf),np.nextafter(np.floor(v/width)*width+width,np.inf))
            for qwidth,twidth in ((0.,0.),(.25,.25),(.5,.5),(1.,1.),(2.,2.),(.5,0.),(0.,.5),(2.,0.),(0.,2.)):
                lo,hi=box(x,qwidth);yl,yh=box(y,twidth);assert np.all(lo<=x)and np.all(x<=hi)and np.all(yl<=y)and np.all(y<=yh)
                t=time.perf_counter();b=bound_partition_joint(model,lo,hi,yl,yh,verify_pair=False)
                base=lift_candidate_set(proof,candidates=names,lower=b.ratio_lower,upper=b.ratio_upper);base_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter();v=lift_shared_partition_rank_set(model,proof,candidates=names,query_lower=lo,query_upper=hi,target_lower=yl,target_upper=yh);ms=(time.perf_counter()-t)*1000
                assert v.independent_possible==base.possible and v.independent_guaranteed==base.guaranteed_numeric_inclusion
                assert set(v.guaranteed)<=set(exact)<=set(v.possible) and set(base.guaranteed_numeric_inclusion)<=set(exact)<=set(base.possible)
                if v.exact_numeric_set:assert v.possible==exact
                rows.append(dict(actor=int(actor),query=int(q),qwidth=qwidth,twidth=twidth,n=n,cal_threshold=proof.threshold,exact_size=len(exact),base_exact=base.exact_numeric_set,
                    shared_exact=v.exact_numeric_set,base_possible=len(base.possible),base_guaranteed=len(base.guaranteed_numeric_inclusion),
                    shared_possible=len(v.possible),shared_guaranteed=len(v.guaranteed),extra_exclusions=v.extra_exclusions,extra_guarantees=v.extra_guarantees,
                    reference_checks=v.reference_checks,reference_refused=v.reference_refused,base_ms=base_ms,shared_ms=ms))
    return dict(seed=meta['seed'],source=meta['source'],rows=rows)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--models',type=Path,required=True);p=a.parse_args()
    manifest=json.loads((p.shards/'manifest.json').read_text());m=json.loads(p.models.read_text());assert manifest==m['manifest']
    pins={(z['seed'],z['source']):next(v['info']for v in z['rows']if v['arm']=='partition'and v['scope']=='mixed'and v['policy']=='rank')for z in m['rows']}
    rows=[]
    for meta in manifest['cases']:
        rows.append(run(p.shards,meta,pins[(meta['seed'],meta['source'])]));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows,model_file_sha=filehash(p.models)),indent=2,allow_nan=False))
if __name__=='__main__':main()
