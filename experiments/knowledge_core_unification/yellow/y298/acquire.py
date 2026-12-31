"""Fixed-budget actual observed event-chart source acquisition, source-disjoint evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y268.audit import decode
from ..y276.bank import canonical,digest
from ..y280.receipts import paired
from ..y297.chart import Chart,directions
MODES=('novelty','fixed','random','low')

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    w=world(seed+20000,36);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];val=[r for r in rows if r['split']=='val']
    fit_names=list(dict.fromkeys(r['source'] for r in fit));val_names=list(dict.fromkeys(r['source'] for r in val))
    base_names=fit_names[:4];new_names=fit_names[4:];pool=val_names[:4];cal_names=val_names[4:]
    def observed(s,part):
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key)
        raws=[];receipt=[]
        for r in sorted([r for r in rows if r['source']==s],key=lambda r:r['gain']):
            a=pairs[r['split'],s,r['gain']];assert all(canonical(v['pins'])==canonical(pins) for v in a.values())
            raws.append(r['raw'][:3] if part=='early' else r['raw'][3:])
            receipt.append([r['gain'],[(k,v['raw']['sha256'],v['vectors']['sha256'],v['winners']) for k,v in sorted(a.items())]])
        physical=digest(canonical([c['owner_pin'],c['encoder']['sha256'],s,part,receipt]))
        return key,p,pins,physical,np.vstack(raws)
    early=[observed(s,'early') for s in base_names];innov=[observed(s,'fourth') for s in new_names];candidates={s:observed(s,'fourth') for s in pool}
    def setup():
        z=Chart(m,c['owner_pin'],'observed-target-event4',early,rank=2,innovation_rank=4)
        for k,p,pins,physical,x in innov:z.admit(k,0,p,pins,physical,x,expected_root=z.root)
        return z,z.compile(expected_root=z.root)
    query={part:np.stack([r['raw'] for r in rows if (r['split']==part if part!='val' else r['split']=='val' and r['source'] in cal_names)]) for part in ('val','gaincal','held')}
    base_ref=None;result={};total_checks=0
    def score(x,y):
        return dict(raw_fraction=(np.sum((x-y)**2,axis=(0,2))/np.maximum(np.sum(x*x,axis=(0,2)),1e-30)).tolist(),projected_mse=np.mean(((x-y)@W)**2,axis=(0,2)).tolist())
    for arm in MODES:
        z,plan=setup();U=z.base.copy();pin=z.base_pin
        base={k:z.encode(x,plan)[0] for k,x in query.items()}
        if base_ref is None:base_ref=base
        else:
            for k,v in base.items():np.testing.assert_array_equal(v,base_ref[k])
        pre={k:score(x,z.reconstruct(x,plan)) for k,x in query.items()};initial_root=z.root;chosen=[];history=[]
        order=np.random.default_rng(seed+2231).permutation(pool).tolist() if arm=='random' else list(pool)
        for step in range(2):
            scores={}
            for s in pool:
                if s in chosen:continue
                x=candidates[s][-1];y=z.reconstruct(x,plan);scores[s]=float(np.sum((x-y)**2)/max(np.sum(x*x),1e-30))
            if arm=='novelty':s=max(scores,key=lambda a:(scores[a],a))
            elif arm=='low':s=min(scores,key=lambda a:(scores[a],a))
            else:s=next(s for s in order if s not in chosen)
            chosen.append(s);k,p,pins,physical,x=candidates[s];z.admit(k,0,p,pins,physical,x,expected_root=z.root)
            plan=z.compile(expected_root=z.root);assert z.base_pin==pin
            for k,v in query.items():np.testing.assert_array_equal(z.encode(v,plan)[0],base[k]);total_checks+=base[k].size
            history.append(dict(scores=scores,selected=s))
        post={k:score(x,z.reconstruct(x,plan)) for k,x in query.items()}
        assert len(chosen)==2 and z.root!=initial_root
        # Independently recompute the final subspace via residual covariance eigensolver.
        x=np.vstack([q[-1] for q in innov]+[candidates[s][-1] for s in chosen]);r=x-(x@U)@U.T;r=r-(r@U)@U.T
        _,V=np.linalg.eigh(r.T@r);Q=V[:,-4:];P=Q@Q.T
        np.testing.assert_allclose(P,plan.innovation@plan.innovation.T,atol=2e-8,rtol=1e-7)
        result[arm]=dict(chosen=chosen,history=history,pre=pre,post=post,max_projector_delta=float(np.max(abs(P-plan.innovation@plan.innovation.T))))
    # Fixed independent criterion, no held tuning. Strict over every equal-budget control.
    gate=all(result['novelty']['post'][p]['raw_fraction'][3]<v['post'][p]['raw_fraction'][3] for arm,v in result.items() if arm!='novelty' for p in ('val','gaincal','held'))
    return dict(seed=seed,checks=checks,candidate_sources=pool,independent_calibration=cal_names,base_coordinate_checks=total_checks,selected_sources_per_arm=2,selected_observed_rows_per_arm=6,results=result,strict_gate=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['strict_gate'],{arm:(v['chosen'],[v['post'][p]['raw_fraction'][3] for p in ('val','gaincal','held')]) for arm,v in r['results'].items()})
if __name__=='__main__':main()
