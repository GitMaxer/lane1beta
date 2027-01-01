"""Independent actual HKB history cohorts; no held outcomes in model selection."""
from collections import Counter
from dataclasses import replace
from time import perf_counter
import json,sys,numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .histories import World,FEATURES,SCHEMA,collect,request,coordinates,alpha_of,field as fact_field
from .law import train,HistoryIndex,predict,route,recover,Law
from .models import FAMILIES,CAL_MAX
SEEDS=(272201,272203,272207)

def key(k):return str(k[0])+":"+k[1]
def held_inputs(w,memory):
    """Actual source-qualified prefix read and separately accessed truth.
    Called only after model selection. No truth passed to predictor.
    """
    cells=[];before={f:[]for f in FEATURES};truth={f:[]for f in FEATURES};alpha={f:[]for f in FEATURES[:3]}
    start=perf_counter()
    for sample in w.held:
        req=request(sample);first=route(w.prefix,req.first);second=route(w.prefix,req.second);rec=recover(memory,req.second)
        assert first is not None and second is not None and rec is not None
        cell=coordinates(first.row,second.row,req.target,w.prefix.roles);assert cell==req.cell
        output=fact_field(factual(w.truth,_probe(req.target)));assert set(output)==set(FEATURES)
        cells.append(cell)
        for f in FEATURES:
            p=rec[0][f][1];q=output[f][1];before[f].append(p);truth[f].append(q)
            if f in alpha:alpha[f].append(alpha_of(p,q))
    return np.array(cells),{f:np.array(v)for f,v in before.items()},{f:np.array(v)for f,v in truth.items()},{
        f:np.array(v)for f,v in alpha.items()},(perf_counter()-start)*1000

def evaluate_models(laws,reports,x,before,truth,alpha):
    out={}
    for (f,family),metric in reports.items():
        law=laws.get((f,family))
        if law is None:out[key((f,family))]=dict(hypotheses=0,abstained=len(x),admitted=False);continue
        assert law.current()
        t=perf_counter();pred=law.spec.predict(x);elapsed=(perf_counter()-t)*1000
        mask=np.isfinite(pred)&(pred>=0)&(pred<=1)
        p=before[f][mask];q=(1-pred[mask,None])*p+pred[mask,None]*np.roll(p,1,axis=1)
        error=np.max(np.abs(q-truth[f][mask]),axis=1)
        ae=np.abs(pred[mask]-alpha[f][mask])
        out[key((f,family))]=dict(admitted=True,hypotheses=int(mask.sum()),abstained=int((~mask).sum()),
            near_exact=int((error<1e-6).sum()),within_tolerance=int((ae<=CAL_MAX).sum()),alpha_mae=float(ae.mean()),alpha_max=float(ae.max()),
            field_mae=float(error.mean()),field_max=float(error.max()),model_predict_ms=elapsed,
            model_heap=metric["model_heap"],model_wire=metric["model_wire"],rank=metric["rank"])
    return out

def selected_actual(w,memory,chosen,truth):
    h=HistoryIndex.issue(w.prefix);out={};start=perf_counter()
    for f in FEATURES:
        statuses=Counter();errors=[];no_action=True
        for i,s in enumerate(w.held):
            res=predict(memory,request(s),f,chosen.get(f),h);statuses[res.status]+=1;no_action&=not res.execution_permitted
            if res.status=="hypothesis":
                assert len(res.source_pins)==4 and res.level is None and all("held-prefix" in p[2]for p in res.source_pins)
                errors.append(float(np.max(np.abs(np.array(res.weights)-truth[f][i]))))
        out[str(f)]=dict(statuses=dict(statuses),near_exact=sum(x<1e-6 for x in errors),max_error=max(errors)if errors else None,no_action=bool(no_action))
    return out,(perf_counter()-start)*1000

def exceptions(w,memory,chosen):
    """Acquire/correct/revoke actual target facts in held prefix owner."""
    law=chosen[FEATURES[0]];s=w.held[0];req=request(s);control_req=request(w.held[1]);o=w.prefix
    def read(mem,req=req,f=FEATURES[0],law=law):return predict(mem,req,f,law,HistoryIndex.issue(o))
    start=read(memory);control=read(memory,control_req)
    assert start.status==control.status=="hypothesis"
    output=[];p=np.asarray(s.states[2][FEATURES[0]])
    a=.10 if start.alpha>.5 else .90
    state=dict(s.states[3]);state[FEATURES[0]]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    def packet(grp,revision,after):
        return paired(s.tag+"-exception","exception-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],after,
                      place=("lab",s.context,s.time),revision=revision)
    red=o.write(packet("red",0,state));assert read(memory).status=="stale_memory"
    memory=memory.refresh();r=read(memory);assert r.status!="hypothesis" and r.weights is None;output.append(("single witness",r.status))
    blue=o.write(packet("blue",0,state));memory=memory.refresh();r=read(memory)
    assert r.status=="observed_fact" and np.max(np.abs(np.asarray(r.weights)-state[FEATURES[0]]))<1e-8 and len(r.source_pins)==2
    assert not r.execution_permitted;output.append(("acquire exception",r.status))
    arb=read(memory,req,FEATURES[3],None);assert arb.status=="observed_fact" and np.max(np.abs(np.asarray(arb.weights)-state[FEATURES[3]]))<1e-8
    output.append(("arbitrary exact source",arb.status))
    state2=dict(state);state2[FEATURES[0]]=tuple(map(float,.6*p+.4*np.roll(p,1)))
    red=o.write(packet("red",1,state2),expected_prior=0);memory=memory.refresh();r=read(memory)
    assert r.status!="hypothesis" and r.weights is None;output.append(("disputed correction",r.status))
    blue=o.write(packet("blue",1,state2),expected_prior=0);memory=memory.refresh();r=read(memory)
    assert r.status=="observed_fact" and np.max(np.abs(np.asarray(r.weights)-state2[FEATURES[0]]))<1e-8
    output.append(("exact revision",r.status))
    o.revoke(blue.receipt);memory=memory.refresh();r=read(memory);assert r.weights is None and r.status!="hypothesis";output.append(("revoke one",r.status))
    o.revoke(red.receipt);memory=memory.refresh();r=read(memory);assert r.weights is None and r.status!="hypothesis";output.append(("revoke both",r.status))
    control2=read(memory,control_req);assert control2.status=="hypothesis" and np.max(np.abs(np.array(control2.weights)-control.weights))<1e-8
    assert law.current()
    # Typed chronology and unknown schema negative requests.
    unknown=[replace(control_req,target=(*control_req.target[:1],"ctx-9",*control_req.target[2:])),
             replace(control_req,target=(*control_req.target[:2],control_req.target[2]+2,*control_req.target[3:])),
             replace(control_req,target=(*control_req.target[:4],"unknown-role",*control_req.target[5:])),
             replace(control_req,second=(*control_req.second[:5],"unknown-entity",control_req.second[6]))]
    for q in unknown:
        result=read(memory,q);assert result.weights is None and result.status!="hypothesis";output.append(("unknown",result.status))
    return dict(cases=output,protected_unrelated=1,law_current=True)

def run(seed,revocation=False):
    start=perf_counter();w=World(seed);w.initial();initial_build=(perf_counter()-start)*1000
    data,proof,meta=collect(w.calibration);initial_meta=dict(meta)
    initial_laws,initial_reports,initial_chosen,common_initial,tentative=train(w.calibration,data,proof,meta,seed)
    t=perf_counter();w.extend();extend_ms=(perf_counter()-t)*1000
    assert all(not law.current()for law in initial_laws.values())
    data,proof,meta=collect(w.calibration)
    laws,reports,chosen,common,tentative_full=train(w.calibration,data,proof,meta,seed,tentative)
    # No held truth has been accessed before all model gates/families freeze.
    require_selected=chosen.get(FEATURES[0]) is not None and chosen.get(FEATURES[1]) is not None
    t=perf_counter();m=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed);acquire_ms=(perf_counter()-t)*1000
    x,before,truth,alpha,source_read_ms=held_inputs(w,m)
    evaluations=evaluate_models(laws,reports,x,before,truth,alpha)
    actual,actual_ms=selected_actual(w,m,chosen,truth)
    # Geometry width crossover is the same held subjects, not extra independent data.
    m256=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=256,seed=seed)
    h=HistoryIndex.issue(w.prefix);paired=0
    for s in w.held[:24]:
        for f in chosen:
            a=predict(m,request(s),f,chosen[f],h);b=predict(m256,request(s),f,chosen[f],h)
            assert a.status==b.status=="hypothesis" and np.max(np.abs(np.array(a.weights)-b.weights))<1e-8;paired+=1
    del m256
    seen=set();cal_heap=heap(w.calibration,seen);prefix_heap=heap(w.prefix,seen);geometry_heap=heap(m,seen);history_heap=heap(h,seen)
    chosen_heap=sum(heap(l,seen)for l in chosen.values())
    oracle_err=float(np.max(np.abs(np.array([w.oracle(c)for c in x])-alpha[FEATURES[0]])))
    result=dict(seed=seed,initial_build_ms=initial_build,extend_ms=extend_ms,initial=dict(metadata=initial_meta,
        reports={key(k):v for k,v in initial_reports.items()},chosen={str(f):l.spec.family for f,l in initial_chosen.items()},
        model_count=len(initial_laws),tentative_count=len(tentative)),
        metadata=meta,reports={key(k):v for k,v in reports.items()},chosen={str(f):l.spec.family for f,l in chosen.items()},
        evaluations=evaluations,actual=actual,width_paired=paired,oracle=dict(alpha_max=oracle_err,parameter_bytes=sum(v.nbytes for v in w.oracle_matrices)),
        memory=dict(calibration_heap=cal_heap,prefix_authority_heap=prefix_heap,geometry_heap=geometry_heap,history_heap=history_heap,
                    selected_law_heap=chosen_heap,common_total=cal_heap+prefix_heap+geometry_heap+history_heap,
                    fit_cal_array_bytes=sum(x.nbytes+y.nbytes for p in data.values()for x,y in p.values()),
                    calibration_raw_bytes=w.calibration._atlas._raw_bytes,prefix_raw_bytes=w.prefix._atlas._raw_bytes),
        timings=dict(acquire_ms=acquire_ms,held_source_read_ms=source_read_ms,actual_prediction_ms=actual_ms))
    # Revoke a genuine calibration source supporting one fit chain; old law
    # invalidates immediately, refit from current qualified receipts only.
    if revocation and require_selected:
        fit_sample=w.fit[7];sid=f"{fit_sample.tag}-event-2.fit-red"
        prior_proof=proof;w.calibration.revoke(_receipt(w.calibration._active[sid][0]))
        assert all(not law.current()for law in laws.values())
        stale=predict(m,request(w.held[0]),FEATURES[0],chosen[FEATURES[0]],HistoryIndex.issue(w.prefix));assert stale.status=="stale_law"
        newdata,newproof,newmeta=collect(w.calibration);assert newmeta["chains"]==meta["chains"]-1 and newproof!=prior_proof
        newlaws,newreports,newchosen,_c,_t=train(w.calibration,newdata,newproof,newmeta,seed,tentative_full)
        assert newchosen.get(FEATURES[0])is not None and newchosen.get(FEATURES[1])is not None
        check=selected_actual(w,m,newchosen,truth)
        result["revocation"]=dict(old_law_stale=stale.status,metadata=newmeta,chosen={str(f):l.spec.family for f,l in newchosen.items()},
            actual=check[0],proof_changed=True)
        chosen=newchosen
    result["exceptions"]=exceptions(w,m,chosen) if FEATURES[0] in chosen else dict(skipped="no qualified structured law")
    return result
if __name__=="__main__":
    for i,seed in enumerate(SEEDS):
        print(json.dumps(run(seed,revocation=i==0)),flush=True)
