"""Actual source receipt tape append/revision/revoke and local law retention."""
import json
from dataclasses import replace
from collections import Counter
from time import perf_counter
import numpy as np
from ..hkb.body import _receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import collect,FEATURES,SCHEMA,request,INITIAL,alpha_of
from ..purple_hkb_deep_law_jan01.bench import held_inputs
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .tape import Tape,sem,prov,count
from .gate import TapeGate,Write,Revoke
from .law import train,predict,rebind,HistoryIndex
from .fixture import fresh,ops,extra,duplicate,revision
SEEDS=(273201,273203)
def key(k):return str(k[0])+":"+k[1]
def compare(tape,cold=False):
    """Independent full source qualification arrays + exact global receipts."""
    t=perf_counter();data,proof,meta=collect(tape.owner);full_ms=(perf_counter()-t)*1000
    assert len(tape.chains)==meta["chains"] and proof==tape.global_proof()
    for f in FEATURES:
        arrays,_=tape.arrays(f)
        for part in ("fit","validate"):
            x,y=arrays[part];a,b=data[f][part];assert np.array_equal(x,a)and np.array_equal(y,b)
    cold_ms=None
    if cold:
        t=perf_counter();other=Tape(tape.owner);cold_ms=(perf_counter()-t)*1000;assert tape.exact(other)
    return dict(full_collect_ms=full_ms,cold_tape_ms=cold_ms,chains=meta["chains"],receipts=meta["source_receipts"],
                roots=[(sem(r).hex(),prov(r).hex(),count(r),v)for r,v in zip(tape.roots,tape.versions)])
def memory(g):
    seen=set();owner=heap(g.owner,seen);guard=heap(g.guard,seen);incidence=heap(g.incidence,seen);tape=heap(g.tape,seen)
    # Explicit logical materialized fast-tape metadata, source facts remain
    # raw journal/Atlas authority. Estimate reference directory encoding
    # using event ordinal 4 bytes, cell ordinal 2 bytes, source receipt refs
    # 4-byte history ordinal, 8-byte alpha, SHA digests + topology.
    x=g.tape
    event_bytes=sum(2+len(k.encode())+4+4*len(v.pins)for k,v in x._events.items())
    # Canonical key bytes + compact event-id refs; partition counters
    from ..hkb.contract import encode
    index_bytes=sum(2+len(encode(k))+4*len(v)for m in (x._prefixes,x._needs)for k,v in m.items())
    split_bytes=sum(2+len(k.encode())+8 for m in (x._entities,x._groups)for k,v in m.items())
    chain_bytes=sum(2+12+1+32+8*sum(a is not None for a in c.alphas)for c in x._chains.values())
    def nodes(n):return 0 if n is None else 1+nodes(n.left)+nodes(n.right)
    tree_nodes=sum(nodes(r)for r in x.roots);tree_bytes=65*tree_nodes+4*sum(count(r)for r in x.roots)
    cells=6*len(x._cells)
    return dict(owner_heap=owner,guard_heap=guard,incidence_heap=incidence,tape_additional_heap=tape,
                total_heap=owner+guard+incidence+tape,source_raw_bytes=g.owner._atlas._raw_bytes,
                materialized_tape_wire=event_bytes+index_bytes+split_bytes+chain_bytes+tree_bytes+cells,
                wire_components=dict(event=event_bytes,index=index_bytes,partition=split_bytes,chain=chain_bytes,tree=tree_bytes,cells=cells),
                tree_nodes=tree_nodes,event_stamps=len(x._events),chains=len(x._chains))
def fit(g,seed,features=FEATURES,previous=None):
    laws,reports,chosen,tentative,common=train(g.tape,seed,features,previous)
    return chosen,tentative,{key(k):v for k,v in reports.items()}
def law_state(law):return dict(current=law.current(),semantic=law.semantic.hex(),provenance=law.provenance.hex(),version=law.version,digest=law.digest,rank=law.spec.rank,family=law.spec.family)
def run(seed):
    w=fresh(seed);PersistentAtlas.attach(w.calibration)
    t=perf_counter();g=TapeGate(w.calibration);cold_ms=(perf_counter()-t)*1000
    initial_mem=memory(g);initial_check=compare(g.tape,True)
    early,tentative,early_reports=fit(g,seed)
    assert 17 in early
    before_law=early[17];results=dict(seed=seed,cold_gate_ms=cold_ms,initial=dict(check=initial_check,memory=initial_mem,chosen={str(f):law_state(l)for f,l in early.items()},reports=early_reports),append=[],local=[])
    def step(label,operations,*,cold=False,append=False):
        start=perf_counter();m=g.transact(operations);total=(perf_counter()-start)*1000
        check=compare(g.tape,cold)
        item=dict(label=label,ops=len(operations),total_ms=total,metrics=m,check=check)
        (results["append"]if append else results["local"]).append(item)
        return item
    pending=w.fit[INITIAL:]
    for i in range(0,len(pending),10):
        chunk=pending[i:i+10]
        step("append-fit",ops(chunk),cold=i in (0,170,350),append=True)
    assert not before_law.current()
    full,tentative,full_reports=fit(g,seed,previous=tentative)
    assert chosen_valid(full)
    results["full"]=dict(chosen={str(f):law_state(l)for f,l in full.items()},reports=full_reports,memory=memory(g))
    # No held truth has been accessed until model families and ranks admitted.
    m=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    x,before,truth,alpha,read_ms=held_inputs(w,m)
    actual,actual_ms=selected_actual(w,m,full,truth);results["held"]=dict(actual=actual,held_read_ms=read_ms,actual_ms=actual_ms)
    req=request(w.held[0]);history=HistoryIndex.issue(w.prefix)
    basepred={f:predict(m,req,f,l,history)for f,l in full.items()}
    old_tt=full[8];old_rule=full[17]
    s=w.fit[7]
    # Genuine qualified source outside any three-event training chain.
    unrelated=[Write(paired("unrelated-orphan","fit-"+grp,"fit",s.ids[0],s.target_pred,s.ids[3],s.states[0],s.states[3],
                            place=("lab",s.context,999)),None)for grp in ("red","blue")]
    item=step("unrelated true source acquisition",unrelated,cold=True)
    assert not item["metrics"]["semantic_features_changed"] and not item["metrics"]["provenance_features_changed"]
    assert old_tt.current() and old_rule.current() and rebind(old_tt)is old_tt and rebind(old_rule)is old_rule
    assert predict(m,req,8,old_tt,history)==basepred[8];assert predict(m,req,17,old_rule,history)==basepred[17]
    item["law_identity_preserved"]=[8,17]
    # Actual new chain with one feature only, so independent rule samples
    # and exact original law capability remain without rebinding/refit.
    extra_sample=extra(w)
    item=step("extra feature8-only qualified chain",ops([extra_sample]),cold=True)
    assert item["metrics"]["semantic_features_changed"]==[8] and item["metrics"]["provenance_features_changed"]==[8]
    assert not old_tt.current() and old_rule.current() and rebind(old_rule)is old_rule
    changed,tentative8,extra_reports=fit(g,seed,features=(8,),previous=tentative)
    assert changed.get(8) is not None
    item["law_identity_preserved"]=[17];item["refit_features"]=[8];item["refit"]=extra_reports
    r=predict(m,req,8,changed[8],history);assert r.status=="hypothesis" and np.max(np.abs(np.array(r.weights)-truth[8][0]))<1e-6
    # Revoke the additional chain support: baseline roots return exactly but
    # old capability must not revive until an explicit source-proof rebind.
    sid="extra-fit-event-2.fit-red"
    item=step("revoke feature8 extra support (ABA roots)",[Revoke(_receipt(w.calibration._active[sid][0]))],cold=True)
    assert g.tape.roots_for(8)[:2]==(old_tt.semantic,old_tt.provenance)and not old_tt.current() and old_rule.current()
    current_tt=rebind(old_tt);assert current_tt.spec is old_tt.spec and current_tt.current() and current_tt is not old_tt
    item["aba_old_stale"]=True;item["same_spec_rebound"]=[8];item["law_identity_preserved"]=[17]
    # Actual revision changes only feature8 sufficient statistic; unchanged
    # feature17 semantics but same source receipt revised means new proof.
    s=w.fit[9];a=alpha_of(s.states[2][8],s.states[3][8]);different=.15 if a>.5 else .85
    item=step("feature8 semantic correction same receipts cohort",revision(s,1,0,different),cold=True)
    assert item["metrics"]["semantic_features_changed"]==[8] and item["metrics"]["provenance_features_changed"]==[8,17,27]
    assert not current_tt.current() and not old_rule.current()
    try:rebind(current_tt);raise AssertionError("semantic change rebound")
    except ValueError:pass
    rule=rebind(old_rule);assert rule.spec is old_rule.spec and rule.current()
    item["same_spec_rebound"]=[17];item["refit_required"]=[8]
    # Correct source back via next exact revision, same semantic root but
    # new actual receipts; reauthorize previous Spec, no fit on held data.
    item=step("exact source correction restore",revision(s,2,1,a,restore=True),cold=True)
    restored_tt=rebind(old_tt);restored_rule=rebind(rule)
    assert restored_tt.spec is old_tt.spec and restored_rule.spec is old_rule.spec
    item["same_spec_rebound"]=[8,17]
    # New competitor prep event of different predicate, same typed temporal
    # right endpoint. Both qualified, local closure disqualifies target.
    s=w.fit[11];comp_pred=f"prep-{(s.cell[3]+1)%4}"
    comp=[Write(paired("competitor-prep","fit-"+grp,"fit",s.ids[0],comp_pred,s.ids[2],s.states[0],s.states[2],
                       place=("lab",s.context,s.time-1)),None)for grp in ("red","blue")]
    item=step("ambiguous prefix competitor",comp,cold=True)
    assert item["metrics"]["tape_affected_targets"]>=1 and not restored_tt.current()
    item=step("revoke ambiguous prefix", [Revoke(_receipt(w.calibration._active["competitor-prep.fit-"+grp][0]))for grp in ("red","blue")],cold=True)
    assert not restored_tt.current()
    restored_tt=rebind(restored_tt);restored_rule=rebind(restored_rule);item["same_spec_rebound"]=[8,17]
    # Wide loss+reacquisition of 24 target chains (48 receipts each).
    wide=w.fit[20:44]
    revokes=[Revoke(_receipt(w.calibration._active[s.tag+"-event-2.fit-"+grp][0]))for s in wide for grp in ("red","blue")]
    item=step("wide revoke 24 target chains",revokes,cold=True)
    assert item["metrics"]["tape_affected_targets"]==24 and not restored_tt.current()
    reacquire=[Write(paired(s.tag+"-event-2","fit-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                           place=("lab",s.context,s.time),revision=1),0)for s in wide for grp in ("red","blue")]
    item=step("wide reacquire 24 target chains",reacquire,cold=True)
    assert item["metrics"]["tape_affected_targets"]==24
    restored_tt=rebind(restored_tt);restored_rule=rebind(restored_rule);item["same_spec_rebound"]=[8,17]
    # Exact same source state after rejected training-leak transaction.
    prior_state=w.calibration._atlas._state;prior_delta=w.calibration._atlas._last_delta
    roots=g.tape.roots;versions=g.tape.versions;token=g.tape.token
    try:g.transact(ops([duplicate(w)]));raise AssertionError("duplicate fit/cal cell accepted")
    except ValueError as ex:assert "duplicate context cell" in str(ex)
    assert w.calibration._atlas._state is prior_state and w.calibration._atlas._last_delta is prior_delta
    assert g.tape.roots is roots and g.tape.versions is versions and g.tape.token is token and restored_tt.current() and restored_rule.current()
    results["leak_rollback"]=dict(exact=True,check=compare(g.tape,True))
    # Existing acquired-exception lifecycle remains separate from law/tape.
    final_laws={8:restored_tt,17:restored_rule}
    results["exceptions"]=exceptions(w,m,final_laws)
    results["final"]=dict(memory=memory(g),check=compare(g.tape,True),chosen={str(f):law_state(l)for f,l in final_laws.items()})
    return results

def chosen_valid(full):return 8 in full and 17 in full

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


if __name__=="__main__":
    for seed in SEEDS:print(json.dumps(run(seed)),flush=True)
