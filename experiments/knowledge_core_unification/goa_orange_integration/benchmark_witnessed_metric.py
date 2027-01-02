"""G11 actual HKB read API: exact external effect bindings + local ranking.
Controlled synthetic interventions, independent source groups and held entities.
All numerical arms receive the identical observed FIT/CAL; HELD read for
audit only after model selection. No actual causal or natural fact claim.
"""
import argparse,json
from statistics import median
from dataclasses import asdict
from ..hkb.contract import encode
from .compact_atlas import compact,naive_bytes
from time import perf_counter
import numpy as np
from .test_witnessed_metric import effect_world,KW,CONTEXTS
from .witnessed_metric import WitnessedMetricSession,_observations
from ..goa_orange_geometry.geometry import ProductChart,ContextMetric,EffectBatch
from ..goa_orange_geometry.learned_orientation import fit_basis,OrientedMetric
from ..goa_orange_geometry.reserved_orientation import ReservedOrientation


def run(seeds):
    rows=[]
    for seed in seeds:
        body,atlas,m,req,values,contexts,_=effect_world(seed,counts=(24,10,12,24,10,12));before=body.dumps();start=perf_counter();s=WitnessedMetricSession.fit(body,atlas,m,req['fit'],req['cal'],**{**KW,'seed':seed});setup_ms=(perf_counter()-start)*1000
        assert body.dumps()==before
        fit,cal=(ss.batch for ss in s.sets)
        # Do not read HELD outcomes until frozen selection has occurred. The
        # map only used its disjoint FIT/CAL geometry anchor subset.
        held=_observations(body,atlas,m,CONTEXTS,req['held'],predicate='effect',axis='outcome2',unit='unit2')
        models={}
        for name,chart in [('isotropic',ProductChart((4,),(0.,))),('diagonal',ProductChart((1,)*4,(0.,)*4))]:
            try:models[name]=ContextMetric.fit(chart,fit)
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        for method in ('random','pca','effect','effect_shuffled'):
            try:models[method]=OrientedMetric.fit(fit_basis(fit,1,method,seed=seed),fit)
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        rmse=lambda model,b:float(np.sqrt(np.mean((model.squared_distance(b.left,b.right,b.context,source_version=m.digest)-b.effect_squared)**2)))
        errors={n:{'held':rmse(model,held.batch),'bytes':model.numeric_nbytes}for n,model in models.items()}
        # Actual G04 projected source -> target query; ranks and evidence are
        # requalified and held measurement labels are not consulted.
        timings=[];calls=0;actual=[];plain_bytes=packed_bytes=0
        for j,c in enumerate(CONTEXTS):
            take=[i for i,v in enumerate(contexts['held'])if v==c];a=tuple(req['held'][i].left_anchor for i in take);q=tuple(req['held'][i].right_anchor for i in take)
            start=perf_counter();out=s.rank(a,q,shares=np.eye(2)[j]);timings.append((perf_counter()-start)*1000);calls+=out.hkb_calls
            plain_bytes+=naive_bytes(out);packed_bytes+=len(compact(out))
            for i,result in zip(take,out.results):
                assert result.status=='candidate_only';row=next(v for v in result.candidates if v.anchor==req['held'][i].left_anchor);actual.append((i,row.squared_distance))
        actual=np.array([v for _,v in sorted(actual)]);direct=s.model.squared_distance(held.batch.left,held.batch.right,held.batch.context,source_version=m.digest)
        assert np.allclose(actual,direct,rtol=0,atol=2e-14)
        growth=None
        if type(s.model)is ReservedOrientation:
            d,t=s.grow(0,req['growfit'],req['growcal'],seed=seed)
            old_mask=held.batch.context[:,0]==0
            old=t.model.squared_distance(held.batch.left[old_mask],held.batch.right[old_mask],held.batch.context[old_mask],source_version=m.digest)
            newheld=_observations(body,atlas,m,CONTEXTS,req['growheld'],predicate='effect',axis='outcome2',unit='unit2')
            growfit=t.sets[-2].batch
            fixed=s.model._fit_target(0,growfit)
            keep=fit.context[:,0]==0
            merged=EffectBatch(np.vstack((fit.left[keep],growfit.left)),np.vstack((fit.right[keep],growfit.right)),np.vstack((fit.context[keep],growfit.context)),np.r_[fit.effect_squared[keep],growfit.effect_squared],tuple(v for v,k in zip(fit.evidence_ids,keep)if k)+growfit.evidence_ids,tuple(v for v,k in zip(fit.source_groups,keep)if k)+growfit.source_groups,m.digest)
            refit=OrientedMetric.fit(fit_basis(merged,2,'effect',seed=seed),merged)
            ref_old=refit.squared_distance(held.batch.left[old_mask],held.batch.right[old_mask],held.batch.context[old_mask],source_version=m.digest)
            newreq=req['growheld'];nr=t.rank(tuple(x.left_anchor for x in newreq),tuple(x.right_anchor for x in newreq),shares=[1.,0.]);new_actual=np.array([next(v.squared_distance for v in q.candidates if v.anchor==p.left_anchor)for q,p in zip(nr.results,newreq)])
            newdirect=t.model.squared_distance(newheld.batch.left,newheld.batch.right,newheld.batch.context,source_version=m.digest);assert np.allclose(new_actual,newdirect,rtol=0,atol=2e-14)
            growth=dict(status=d.status,accepted=d.accepted,old_unrevised_exact=int(np.sum(old==direct[old_mask])),old_unrevised_count=len(old),cal_incumbent=d.incumbent_cal_rmse,cal_fixed=d.fixed_cal_rmse,cal_grown=d.grown_cal_rmse,active=t.model.active,capacity=t.model.capacity,numeric_bytes=t.model.numeric_nbytes,spent_calls=t.setup_calls,new_held_count=len(newheld.batch.left),new_held_rmse={name:rmse(model,newheld.batch)for name,model in [('incumbent',s.model),('fixed',fixed),('reserve',t.model),('refit',refit)]},refit_old_exact=int(np.sum(ref_old==direct[old_mask])),refit_bytes=refit.numeric_nbytes,new_rank_hkb_calls=nr.hkb_calls,new_audit_hkb_calls=newheld.calls)
        assert body.dumps()==before
        rows.append(dict(seed=seed,selected=s.method,cal=s.cal_rmse,held_rmse=rmse(s.model,held.batch),actual_projected_rmse=float(np.sqrt(np.mean((actual-held.batch.effect_squared)**2))),rank_pairs=len(actual),baseline_errors=errors,fit_effects=len(fit.left),cal_effects=len(cal.left),held_effects=len(actual),setup_hkb_calls=s.setup_calls,held_audit_calls=held.calls,rank_hkb_calls=calls,setup_ms=setup_ms,rank_ms_by_context=timings,numeric_bytes=s.model.numeric_nbytes,atlas_coordinate_bytes=atlas.coordinate_bytes,atlas_receipt_bytes=atlas.receipt_bytes,effect_fit_cal_numeric_bytes=sum(v.nbytes for u in s.sets for v in (u.batch.left,u.batch.right,u.batch.context,u.batch.effect_squared)),effect_receipt_packet_bytes=sum(len(v.request.packet)+len(encode([v.frame_sha,v.pins,v.roles,v.groups,v.coordinate_pins,v.coordinate_roles,v.evidence_id]))for u in s.sets for v in u.receipts),rank_naive_bytes=plain_bytes,rank_compact_bytes=packed_bytes,growth=growth))
    return dict(caveat='Actual HKB KnowledgeBody.read/Frame API, synthetic declared exact squared physical outcomes, not external causal validity or semantic/native qualification. Strict disjoint effect and geometry groups, disjoint endpoint anchors and unordered pairs across splits. Source-qualified temporary geometry, no factual writes by learner. Held source projections compared to held observed target geometry with float64 tolerance.',summary=dict(panels=len(rows),promoted=sum(r['selected']=='effect'for r in rows),held_pairs=sum(r['rank_pairs']for r in rows),median_selected_rmse=median(r['held_rmse']for r in rows),median_setup_ms=median(r['setup_ms']for r in rows),median_rank_ms=median(v for r in rows for v in r['rank_ms_by_context']),growths=sum(r['growth'] is not None and r['growth']['accepted']for r in rows),old_unrevised_exact=sum(r['growth']['old_unrevised_exact']for r in rows if r['growth']),old_unrevised_count=sum(r['growth']['old_unrevised_count']for r in rows if r['growth'])),rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2017,2029,2039,2053,2063,2081]);a=p.parse_args();print(json.dumps(run(a.seeds),indent=2))
