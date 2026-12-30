"""V14 detached packed native-chronology candidate (separate numerical regime).
Never installs a native hook. V13 R11 exact .02 is NOT R12 .01 PoleBridge.
"""
from __future__ import annotations
import importlib.util,sys
from pathlib import Path
import numpy as np
from typed_geometry import require,sha,canon
from packed_bridge_v13 import Shape,byte_sha,DOSE
from packed_batch_v13b import BoundedBatchBridge
REF=Path(__file__).resolve().parent.parent/'blue_hmce_research/transition_bridge.py'
REF_SHA='904f87f7a7f572b9f5987ea9eb190656dec5cb66f36de4e5f03da2c524e70f8a'
SHAPE=Shape(64,64,4,2)
def unit(x):
    z=np.asarray(x,dtype=np.float64);require(z.shape==(64,)and np.isfinite(z).all()and np.linalg.norm(z)>1e-10,'actual nondegenerate pole64');return z/np.linalg.norm(z)
def dense_control(seed):
    require(sha(REF.read_bytes())==REF_SHA,'exact private frozen rank2 comparator')
    name='_v14_private_r11_dense'
    spec=importlib.util.spec_from_file_location(name,REF);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    m.NIN=64;m.NOUT=64;m.WIDTH=4;m.RANK=2
    return m.Bridge('dense',seed)
def radial(model,dose):
    if dose<=1e-14:return 0.
    m=model.matrix();n=float(np.linalg.norm(m));require(n>dose,'matched realized structural path infeasible')
    if model.mode=='dense':model.left*=1-dose/n
    else:model.val*=1-dose/n
    actual=float(np.linalg.norm(model.matrix()-m));require(abs(actual-dose)<2e-10,'matched structural path')
    return actual
def fit_packed_detached(observations,*,seed=0):
    """Actual-lease caller must independently verify paired physical provenance.
    This pure function cannot authorize native action even on positive CAL.
    """
    report=dict(engine='V13/R11-exact-packed-64x64x4',dose=DOSE,scope='detached independent chronology CAL, never native transport',native_authority=False,qualified=False,receipts=[])
    try:
        by={}
        for o in observations:
            require(o.split in ('fit','cal'),'held sources forbidden in transition fit')
            k=(o.split,o.group,o.order);t=by.get(k)
            if t is not None:require(t.row_ids==o.row_ids and byte_sha(t.first)==byte_sha(o.first)and byte_sha(t.second)==byte_sha(o.second),'exact duplicate template/query event authority')
            else:by[k]=o
        fit=[x for x in by.values()if x.split=='fit'];cal=[x for x in by.values()if x.split=='cal']
        groups=lambda r:{x.group for x in r}
        require(len(fit)>=4 and len(cal)>=4 and len(groups(fit))>=2 and len(groups(cal))>=2 and not(groups(fit)&groups(cal)),'independent chronology source groups')
        # Observed function must be identifiable in the actual proposed input
        # chart. Same normalized first native pole with incompatible second
        # pole cannot be learned by a deterministic transition operator.
        xrefs={};fit_codes=set();cal_codes=set()
        for o in (*fit,*cal):
            k=byte_sha(unit(o.first));target=byte_sha(unit(o.second))
            require(k not in xrefs or xrefs[k]==target,'contradictory actual first-pole transition observations; no average-as-knowledge')
            xrefs[k]=target
            (fit_codes if o.split=='fit'else cal_codes).add(k)
        require(not(fit_codes&cal_codes),'identical physical first-pole FIT/CAL repeats are not independent generalization')
        report['input_evidence']=dict(unique_fit=len(fit_codes),unique_cal=len(cal_codes),fit_cal_overlap=0,contradiction_count=0)

        for cohort in (fit,cal):
            for x in cohort:
                opp=[y for y in cohort if y.group==x.group and y.order==x.order[::-1]]
                require(len(opp)==1 and x.row_ids==opp[0].row_ids[::-1]and byte_sha(x.first)==byte_sha(opp[0].second)and byte_sha(x.second)==byte_sha(opp[0].first),'exact observed reverse event pair')
        models={m:BoundedBatchBridge('adaptive'if m in ('adaptive','deranged','frozen')else'fixed',seed,SHAPE)for m in ('adaptive','fixed','deranged','frozen')}
        models['dense_rank2']=dense_control(seed)
        rng=np.random.default_rng(seed+99)
        for phase,ctx in enumerate(('Dawn','Night')):
            cohort=sorted((x for x in fit if x.context==ctx),key=lambda x:x.source_id);require(len(cohort)>=2,'independent observed context transitions')
            wrong={x.source_id:cohort[(i+1)%len(cohort)]for i,x in enumerate(cohort)}
            for epoch in range(8):
                for i in rng.permutation(len(cohort)):
                    x=cohort[int(i)]
                    for mode,m in models.items():
                        y=wrong[x.source_id]if mode=='deranged'else x;dose,op,support=m.update(unit(x.first),unit(y.second))
                        report['receipts'].append(dict(stage='write',source=x.source_id,observed_target=y.source_id,mode=mode,phase=phase,epoch=epoch,
                            dose=dose,operator_sha=op,structural_sha=support))
                structural={mode:m.adapt(mode in ('adaptive','deranged')or(mode=='frozen'and phase==0))for mode,m in models.items()}
                maxd=max(q['operator_prune_dose']for q in structural.values())
                for mode,m in models.items():
                    q=structural[mode];extra=radial(m,maxd-q['operator_prune_dose'])
                    report['receipts'].append(dict(stage='structure',mode=mode,phase=phase,epoch=epoch,prune=q,radial=extra,matched_path=maxd,
                                                   operator_sha=byte_sha(m.matrix())))
        scores={}
        for o in cal:
            t=unit(o.second);p={k:m.predict(unit(o.first))for k,m in models.items()}
            scores[o.source_id]={'stock':float(unit(o.first)@t),**{k:float(unit(v)@t)if np.linalg.norm(v)>1e-10 else -1. for k,v in p.items()}}
        gates={}
        for g in sorted(groups(cal)):
            rr=[scores[x.source_id]for x in cal if x.group==g]
            means={k:float(np.mean([r[k]for r in rr]))for k in rr[0]}
            gates[str(g)]=dict(means=means,passed=means['adaptive']>=max(v for k,v in means.items()if k!='adaptive')+.05)
        ok=all(g['passed']for g in gates.values())and all(r['adaptive']>=r['stock']+.05 for r in scores.values())
        report.update(qualified=bool(ok),gates=gates,scores=scores,fit_ids=[x.source_id for x in fit],cal_ids=[x.source_id for x in cal],
                      params=256,inference_multiplications=256,operator_sha=byte_sha(models['adaptive'].matrix()),
                      model_snapshot= dict(shape=SHAPE.__dict__,support_b64=__import__('base64').b64encode(models['adaptive'].support.tobytes()).decode(),
                                           weight_b64=__import__('base64').b64encode(models['adaptive'].val.tobytes()).decode(),bytes=models['adaptive'].bytes()),expression_claim=False)
        return (models['adaptive']if ok else None),report
    except (RuntimeError,ValueError,TypeError,AssertionError)as e:
        report['refusal']=str(e);return None,report
