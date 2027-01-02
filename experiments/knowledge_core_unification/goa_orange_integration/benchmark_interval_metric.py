"""G14 exact HKB-source interval outcomes, independent CAL and point HELD.
Fixture author declares interval-valued observed outcomes. Learner never
publishes a midpoint/endpoint as a fact; those are matched diagnostic arms.
"""
import argparse,json
from statistics import median
from time import perf_counter
import numpy as np
from .test_witnessed_metric import effect_world,CONTEXTS
from .witnessed_metric import _observations
from .interval_effect_session import IntervalEffectSession
from ..goa_orange_geometry.geometry import ContextMetric


def run(seeds):
    rows=[]
    for seed in seeds:
        for regime in ('mixed','asymmetric','symmetric','broad'):
            body,atlas,m,r,v,c,_=effect_world(seed,counts=(24,10,12,0,0),effect_law='diagonal',interval_regime=regime);before=body.dumps();start=perf_counter();s=IntervalEffectSession.fit(body,atlas,m,r['fit'],r['cal'],contexts=CONTEXTS,predicate='effect',axis='outcome2',unit='unit2',dims=(1,1,1,1));ms=(perf_counter()-start)*1000
            held=_observations(body,atlas,m,CONTEXTS,r['held'],predicate='effect',axis='outcome2',unit='unit2')
            b=held.batch;prior=ContextMetric(s.model.chart,np.ones_like(s.model.weights),m.digest,s.model.evidence_ids)
            models=dict(interval=s.model,midpoint=s.midpoint_diagnostic,low_endpoint=s.endpoint_diagnostics[0],high_endpoint=s.endpoint_diagnostics[1],prior=prior)
            pred={name:fit.squared_distance(b.left,b.right,b.context,source_version=m.digest)for name,fit in models.items()}
            errors={name:float(np.sqrt(np.mean((p-b.effect_squared)**2)))for name,p in pred.items()}
            exact=0;rank_calls=0
            if s.calibrated:
                anchor=tuple(p.left_anchor for p in r['held']);q=tuple(p.right_anchor for p in r['held']);rank=s.rank(anchor,q,shares=b.context,candidate_sets=tuple((a,)for a in anchor));v=np.array([p.candidates[0].squared_distance for p in rank.results]);assert np.allclose(v,pred['interval'],rtol=0,atol=2e-14);rank_calls=rank.hkb_calls;exact=len(v)
            else:
                q=r['held'][0];status=s.rank((q.left_anchor,),(q.right_anchor,),shares=[1.,0.]);assert status.results[0].status=='interval_no_qualified_gain'
            assert body.dumps()==before
            rows.append(dict(seed=seed,regime=regime,promoted=s.calibrated,cal_scores=s.cal_scores,held_rmse=errors,held_pairs=len(b.left),actual_ranked_pairs=exact,numeric_bytes=s.model.numeric_nbytes,fit_intervals=len(s.fit_observations.batch.low),mean_fit_width=float(np.mean(s.fit_observations.batch.high-s.fit_observations.batch.low)),mean_cal_width=float(np.mean(s.cal_observations.batch.high-s.cal_observations.batch.low)),setup_hkb_calls=s.setup_calls,rank_hkb_calls=rank_calls,held_audit_calls=held.calls,setup_ms=ms))
    summary={}
    for regime in ('mixed','asymmetric','symmetric','broad'):
        z=[r for r in rows if r['regime']==regime];summary[regime]=dict(panels=len(z),promoted=sum(r['promoted']for r in z),held_pairs=sum(r['held_pairs']for r in z),actual_ranked_pairs=sum(r['actual_ranked_pairs']for r in z),median_held_rmse={k:median(r['held_rmse'][k]for r in z)for k in z[0]['held_rmse']},setup_calls=sum(r['setup_hkb_calls']for r in z),numeric_bytes=z[0]['numeric_bytes'])
    return dict(caveat='Actual HKB KnowledgeBody.read/Frame, controlled synthetic interval-censored squared outcomes. Exact same FIT/CAL source groups, geometry and numeric payload in interval and point-diagnostic arms. Held point outcomes are independent fixture labels read only after frozen CAL gate. Promoted only if interval CAL loss beats midpoint, both endpoint regressions and untrained positive prior by ≥2%; broad lack of identifiability refuses. No HKB write by learner, or physical/native/semantic proof.',rows=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2411,2423,2441,2459,2473,2503]);a=p.parse_args();print(json.dumps(run(a.seeds),indent=2))
