"""G13 actual HKB external source-only correction with independent contexts.
Fixture author revises task-a outcome witnesses by existing CAS; learners
only read. Coordinate map, source geometry and task-b receipts stay fixed.
"""
import argparse,json
from statistics import median
from time import perf_counter
import numpy as np
from .test_local_effect_family import family_fixture,change_one
from .test_witnessed_metric import KW,CONTEXTS
from .witnessed_metric import WitnessedMetricSession,_observations


def run(seeds):
    rows=[]
    for seed in seeds:
        body,atlas,m,r,v,c,raw,f=family_fixture(seed,counts=(24,10,12,0,0));shared=WitnessedMetricSession.fit(body,atlas,m,r['fit'],r['cal'],**{**KW,'rank':2,'reserve':0,'seed':seed});target=atlas.region('right');held=r['held']
        queries=tuple(p.right_anchor for p in held);anchors=tuple(p.left_anchor for p in held);candidate_sets=tuple((p.left_anchor,)for p in held);shares=np.array([np.eye(2)[CONTEXTS.index(k)]for k in c['held']]);
        predict=lambda b:np.array([q.candidates[0].squared_distance for q in b.results])
        old=f.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets);old_s=shared.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets);old_p=predict(old);old_sp=predict(old_s)
        rng=np.random.default_rng(seed+5127);axis=rng.normal(size=4);axis/=np.linalg.norm(axis);revision_count=0;updated={}
        for split in ('fit','cal','held'):
            j=0
            for pair,context in zip(r[split],c[split]):
                if context!='task-a':continue
                d=np.asarray(target.point(pair.left_anchor).coordinate)-np.asarray(target.point(pair.right_anchor).coordinate);value=float(.25*(d@d)+4.2*(d@axis)**2)
                change_one(body,raw,split,'task-a',j,value);updated[split,j]=value;j+=1;revision_count+=2
        stale=f.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets);stale_s=shared.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets)
        old_b=np.flatnonzero(shares[:,1]>0);changed=np.flatnonzero(shares[:,0]>0)
        assert all(stale.results[i]==old.results[i]for i in old_b) and all(stale.results[i].status=='stale_context_effect_evidence'for i in changed)
        assert all(y.status=='stale_effect_evidence'for y in stale_s.results)
        before=body.dumps();ta=tuple(x for x,k in zip(r['fit'],c['fit'])if k=='task-a');ca=tuple(x for x,k in zip(r['cal'],c['cal'])if k=='task-a')
        start=perf_counter();f2=f.refit_context('task-a',ta,ca,rank=1,seed=seed);local_ms=(perf_counter()-start)*1000
        start=perf_counter();shared2=WitnessedMetricSession.fit(body,atlas,m,r['fit'],r['cal'],**{**KW,'rank':2,'reserve':0,'seed':seed});shared_ms=(perf_counter()-start)*1000
        assert f2.branches[1]is f.branches[1]
        new=f2.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets);new_s=shared2.rank(anchors,queries,shares=shares,candidate_sets=candidate_sets);npred=predict(new);nspred=predict(new_s)
        assert all(new.results[i]==old.results[i]for i in old_b) and np.array_equal(npred[old_b],old_p[old_b]) and body.dumps()==before
        audit=_observations(body,atlas,m,CONTEXTS,held,predicate='effect',axis='outcome2',unit='unit2');truth=audit.batch.effect_squared
        rmse=lambda p,i:float(np.sqrt(np.mean((p[i]-truth[i])**2)))
        rows.append(dict(seed=seed,source_revisions=revision_count,old_context_queries=len(old_b),changed_context_queries=len(changed),old_context_full_lineage_exact=sum(new.results[i]==old.results[i]for i in old_b),shared_old_context_numeric_exact=int(np.sum(nspred[old_b]==old_sp[old_b])),local_old_rmse=rmse(npred,old_b),shared_old_rmse=rmse(nspred,old_b),local_new_rmse=rmse(npred,changed),shared_new_rmse=rmse(nspred,changed),local_pre_revision_error_on_new_law=rmse(old_p,changed),local_refit_ms=local_ms,shared_refit_ms=shared_ms,local_refit_hkb_calls=f2.branches[0].setup_calls,shared_refit_hkb_calls=shared2.setup_calls,local_numeric_bytes=f2.model.numeric_nbytes,shared_numeric_bytes=shared2.model.numeric_nbytes,local_methods=[x.method for x in f2.branches],shared_method=shared2.method,held_audit_calls=audit.calls))
    return dict(caveat='Actual HKB KnowledgeBody.read/Frame and source CAS revisions, synthetic declared exact squared outcomes, not external causal validity. Task-a effect observations alone revised; same coordinate map/unchanged task-b source. Strict zero-share context locality and stale positive-share refusal. Shared rank2 refit versus independent rank1 branches; actual selected baseline bytes charged. Held outcomes read after frozen refit; no learner writes, native or semantic claim.',rows=rows,summary=dict(panels=len(rows),source_revisions=sum(r['source_revisions']for r in rows),old_context_exact=sum(r['old_context_full_lineage_exact']for r in rows),old_context_count=sum(r['old_context_queries']for r in rows),shared_old_context_exact=sum(r['shared_old_context_numeric_exact']for r in rows),local_new_median_rmse=median(r['local_new_rmse']for r in rows),shared_new_median_rmse=median(r['shared_new_rmse']for r in rows),local_old_median_rmse=median(r['local_old_rmse']for r in rows),shared_old_median_rmse=median(r['shared_old_rmse']for r in rows),local_refit_calls=sum(r['local_refit_hkb_calls']for r in rows),shared_refit_calls=sum(r['shared_refit_hkb_calls']for r in rows),median_refit_speed=median(r['shared_refit_ms']/r['local_refit_ms']for r in rows)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2311,2333,2347,2371,2381,2399]);a=p.parse_args();print(json.dumps(run(a.seeds),indent=2))
