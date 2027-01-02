"""Fresh MHEALTH actor/activity splits: calibrated discrepancy vs simple scores.

Five FIT, three CAL, two HELD actors; same exact synchronized source views,
not independent evidence. Source-only acquisition fixed 20 and full. Gates
frozen from CAL only, then held prediction/status commitment before audit.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import numpy as np
from .benchmark_multichart_acquisition import prepare,MHEALTH_SHA
from .predictive_anchor_acquisition import acquire_predictive_indices
from .multichart_acquisition import fit_multichart
from .multichart_agreement import compact_agreement,score_arrays,calibrate_gate,read_agreement,SourceObservation,SCORES
from .benchmark_anchor_acquisition import read_rows,read_all
from .benchmark_wisdm_interspace import weights,moments
from .prepare_chain_shards import file_hash

SEEDS=(13001,13003,13007,13009,13033,13037)
COVERAGES=(.5,.8)


def _average(x,g,mask):return None if not np.any(mask)else float(weights(g[mask])@x[mask])


def qualify(model,pred,Y,g):
    z=model.target_overlap(Y);w=weights(g);e=np.mean((pred-z)**2,axis=1);base=float(w@np.mean(z**2,axis=1));gain=1-float(w@e)/max(base,1e-12)
    total=float(w@np.sum(((Y-model.target_mean)/model.target_scale)**2,axis=1));coverage=float(w@np.sum(z**2,axis=1))/max(total,1e-12)
    return bool(gain>=.05 and coverage>=.30),gain,coverage


def evaluate(root,meta):
    start=perf_counter();src=root/meta['source_path'];assert file_hash(src)==meta['source_sha']
    with np.load(src,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_ms=1000*(perf_counter()-start);A=s['fit_a'];B=s['fit_b'];g=s['fit_g'];Q1=s['held_a'];Q2=s['held_b'];X=np.column_stack((A,B));Q=np.column_stack((Q1,Q2));width=A.shape[1]
    parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:]);assert tuple(map(len,parts))==(5,3,2)
    plans=[]
    for name,budget,method in (('A_opt20',20,'a_opt'),('D_opt20',20,'d_opt'),('full',len(A),'prefix')):
        p=acquire_predictive_indices(X,g,Q,budget,method=method,seed=meta['seed']);plans.append((name,budget,p))
    selection=sha256(json.dumps([(m,b,p.selected)for m,b,p in plans],separators=(',',':')).encode()).hexdigest()
    states=[];digest=sha256(selection.encode())
    for name,budget,p in plans:
        idx=list(p.selected)
        if name=='full':
            yy,bb,ms=read_all(root/meta['fit_path'],width);Y=yy[idx]
        else:Y,bb,ms=read_rows(root/meta['fit_path'],idx,width)
        family,fit_ms=fit_multichart(A[idx],B[idx],Y,g[idx],rank=2);op=compact_agreement(family['single_A'],family['single_B'])
        cA,cB,cf=op.pair(s['cal_a'],s['cal_b']);hA,hB,hf=op.pair(Q1,Q2)
        # Compact exact single prediction parity, common fused arithmetic
        # differs only final summation order (no missing-view fill).
        np.testing.assert_array_equal(hA,family['single_A'].overlap(Q1));np.testing.assert_array_equal(hB,family['single_B'].overlap(Q2))
        np.testing.assert_allclose(hf,family['fusion_equal'].overlap(Q1,Q2),atol=2e-14,rtol=0)
        cs=score_arrays(op,s['cal_a'],s['cal_b'],tuple(map(str,s['cal_id'])),meta['seed']);hs=score_arrays(op,Q1,Q2,tuple(map(str,s['held_id'])),meta['seed'])
        cp={};hp={}
        for k,m in family.items():
            cp[k]=m.overlap(*tuple((s['cal_a'],s['cal_b'])[i]for i in m.input_charts));hp[k]=m.overlap(*tuple((Q1,Q2)[i]for i in m.input_charts));digest.update(cp[k].tobytes());digest.update(hp[k].tobytes())
        states.append(dict(name=name,budget=budget,plan=p,family=family,op=op,cp=cp,hp=hp,cf=cf,hf=hf,cA=cA,cB=cB,hA=hA,hB=hB,cs=cs,hs=hs,target_bytes=bb,target_ms=ms,fit_ms=fit_ms))
    pred_commit=digest.hexdigest()
    CY,cb,cm=read_all(root/meta['cal_path'],width);cg=s['cal_g'];hg=s['held_g'];status_digest=sha256(pred_commit.encode())
    for st in states:
        op=st['op'];family=st['family'];ct=op.target_overlap(CY);errors=np.mean((st['cf']-ct)**2,axis=1)
        qualification={k:qualify(m,st['cp'][k],CY,cg)for k,m in family.items()};singles=tuple(qualification[k][0]for k in ('single_A','single_B'));fusion_ok=qualification['fusion_equal'][0]
        gates={};masks={};statuses={}
        for score in SCORES:
            for coverage in COVERAGES:
                gate=calibrate_gate(st['cs'][score],errors,cg,name=score,coverage=coverage);active=gate.active and all(singles)and fusion_ok
                accepted=st['hs'][score]<=gate.threshold if active else np.zeros(len(Q1),bool)
                gates[score,coverage]=gate;masks[score,coverage]=accepted;status_digest.update(accepted.tobytes())
        # Deterministic simulated missing one view: missing mask chosen from
        # exact query ID hash, no target. If present view was independently
        # CAL-qualified, exact single overlap, never fused agreement.
        gate=gates['discrepancy',.5];gate=replace(gate,active=gate.active and fusion_ok);missing=[];wrong=[]
        identities=tuple(map(str,s['held_id']));n=len(identities)
        for i,k in enumerate(identities):
            obsA=SourceObservation(k,tuple(Q1[i]));obsB=SourceObservation(k,tuple(Q2[i]));choice=int.from_bytes(sha256(f'missing:{meta["seed"]}:{k}'.encode()).digest()[:2],'big')%4
            if choice==0:obsA=None
            elif choice==1:obsB=None
            r=read_agreement(op,gate,obsA,obsB,single_qualified=singles,seed=meta['seed']);missing.append((choice,r))
            # Actual distinct window identities, one adjacent and one from
            # another actor. Numerical score cannot establish false identity.
            for j in ((i+1)%n,(i+n//2)%n):
                x=read_agreement(op,gate,SourceObservation(k,tuple(Q1[i])),SourceObservation(identities[j],tuple(Q2[j])),single_qualified=singles,seed=meta['seed']);assert x.status=='identity_mismatch';wrong.append(x.status)
        wrong_num={}
        for shift in (1,n//2):
            bad=score_arrays(op,Q1,np.roll(Q2,-shift,axis=0),identities,meta['seed'])['discrepancy'];wrong_num[str(shift)]=dict(total=len(bad),flagged=int(np.sum(bad>gate.threshold)),genuine_flagged=int(np.sum(st['hs']['discrepancy']>gate.threshold)))
        status_digest.update(json.dumps([(x,r.status,r.overlap)for x,r in missing],separators=(',',':')).encode());status_digest.update(json.dumps(wrong,separators=(',',':')).encode())
        st.update(qualification=qualification,singles=singles,fusion_ok=fusion_ok,gates=gates,masks=masks,missing=missing,wrong=wrong,wrong_num=wrong_num)
    status_commit=status_digest.hexdigest()
    HY,hb,hm=read_all(root/meta['held_path'],width);_,metric=moments(CY,weights(cg));rows=[];missing_rows=[]
    for k in ('fit','cal','held'):assert file_hash(root/meta[k+'_path'])==meta[k+'_sha']
    for st in states:
        op=st['op'];ht=op.target_overlap(HY);hf=st['hf'];he=np.mean((hf-ht)**2,axis=1);diag=np.mean(((op.diagnostic(hf)-HY)/metric)**2,axis=1);identities=s['held_id']
        comparator_errors={k:np.mean((st['hp'][k]-ht)**2,axis=1)for k in ('joint','single_fit_best','fusion_fit')}
        for scope in ('known','held_activity'):
            known=np.isin(s['held_act'],meta['known']);mask=known if scope=='known'else ~known;total=int(mask.sum());baseline=_average(he,hg,mask)
            common=dict(seed=meta['seed'],target=meta['target'],acquisition=st['name'],budget=st['budget'],scope=scope,held_rows=total,
                source_candidate_bytes=A.nbytes+B.nbytes,query_source_bytes=Q1.nbytes+Q2.nbytes,source_setup_ms=source_ms,fit_target_bytes=st['target_bytes'],cal_target_bytes=cb,
                target_read_ms=st['target_ms'],cal_read_ms=cm,held_audit_bytes=hb,held_audit_ms=hm,fit_family_ms=st['fit_ms'],planner_ms=0. if st['name']=='full'else st['plan'].planner_ms,
                map_rank=op.rank,unknown_target_rank=op.unknown_rank,compact_map_bytes=op.map_bytes,baseline_projected_mse=baseline,baseline_diagnostic_mse=_average(diag,hg,mask),
                single_qualified=st['singles'],fusion_qualified=st['fusion_ok'],execution_permitted=False)
            for model,m in st['family'].items():
                err=np.mean((st['hp'][model]-ht)**2,axis=1);d=np.mean(((m.diagnostic(*tuple((Q1,Q2)[i]for i in m.input_charts))-HY)/metric)**2,axis=1)
                rows.append(dict(**common,arm=model,coverage_target=1.,threshold=None,gate_active=st['qualification'][model][0],cal_gain=st['qualification'][model][1],
                                 cal_coverage=st['qualification'][model][2],served_rows=total if st['qualification'][model][0]else 0,served_projected_mse=_average(err,hg,mask)if st['qualification'][model][0]else None,
                                 served_diagnostic_mse=_average(d,hg,mask)if st['qualification'][model][0]else None,matched_rows=total,matched_projected_mse=_average(err,hg,mask),matched_diagnostic_mse=_average(d,hg,mask),map_bytes=m.map_bytes))
            for score in SCORES:
                values=st['hs'][score]
                for coverage in COVERAGES:
                    gate=st['gates'][score,coverage];accepted=mask&st['masks'][score,coverage]
                    # Offline same coverage diagnostic ranking only source
                    # score; no held outcome used to choose ranking/threshold.
                    ids=np.flatnonzero(mask);order=ids[np.lexsort((identities[ids],values[ids]))];matched=np.zeros(len(HY),bool);matched[order[:max(1,int(np.floor(total*coverage)))]]=True
                    rows.append(dict(**common,arm=score,coverage_target=coverage,threshold=gate.threshold,gate_active=bool(gate.active and all(st['singles'])and st['fusion_ok']),
                        cal_gain=gate.cal_gain,cal_coverage=gate.cal_coverage,cal_groups=gate.cal_groups,served_rows=int(accepted.sum()),served_projected_mse=_average(he,hg,accepted),served_diagnostic_mse=_average(diag,hg,accepted),
                        matched_rows=int(matched.sum()),matched_projected_mse=_average(he,hg,matched),matched_diagnostic_mse=_average(diag,hg,matched),map_bytes=op.map_bytes+8,
                        matched_comparator_mse={k:_average(e,hg,matched)for k,e in comparator_errors.items()},
                        served_comparator_mse={k:_average(e,hg,accepted)if st['qualification'][k][0]else None for k,e in comparator_errors.items()}))
            mm=[];counts={};missing_held=0;single_errors=[]
            for i,(choice,res)in enumerate(st['missing']):
                if not mask[i]:continue
                counts[res.status]=counts.get(res.status,0)+1
                if choice in (0,1):missing_held+=1
                if res.status=='single_source_candidate':
                    truth=ht[i];e=float(np.mean((np.asarray(res.overlap)-truth)**2));single_errors.append(e)
                    expected=st['hB'][i]if res.source_views==(1,)else st['hA'][i];np.testing.assert_allclose(res.overlap,expected,rtol=0,atol=2e-14)
            missing_rows.append(dict(**common,missing_rows=missing_held,status_counts=counts,single_fallback_projected_mse=None if not single_errors else float(np.mean(single_errors)),
                                     actual_wrong_identity_refusals=len(st['wrong'])if scope=='known'else 0,wrong_pair_numeric_diagnostic=st['wrong_num']if scope=='known'else {},agreement_map_bytes=op.map_bytes))
    return dict(seed=meta['seed'],target=meta['target'],selection_commitment=selection,prediction_commitment=pred_commit,status_commitment=status_commit,rows=rows,missing_rows=missing_rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.archive:prepare(a.archive,a.shards,seeds=SEEDS,cal_count=3)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['archive_sha']==MHEALTH_SHA;cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(f"{meta['seed']} {meta['target']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.multichart-agreement.v1',archive_sha=MHEALTH_SHA,descriptor_rows=m['descriptor_rows'],cases=cases),sort_keys=True,indent=2,allow_nan=False))
