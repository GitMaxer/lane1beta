"""Matched actual source acquisition: passive versus address coverage.
All arm selections and law admissions finish before held truth is revised/read.
"""
from time import perf_counter
from dataclasses import asdict
import json,resource
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Revoke
from ..purple_hkb_fast_tape_jan01.law import train,rebind
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import batch,law_facts,actual_read
from ..purple_hkb_patch_bank_jan01.bank import Bank,rebind_bank,ALL,heap
from ..purple_hkb_long_lifecycle_jan01.policy import candidates,choose,detect
from .fixture import *
from .certificate import certify,prepare
from .admission import acquisition_candidates
CASES=((277201,"structured"),(277203,"structured"),(277207,"random"),(277209,"random"))
ARMS=("passive","targeted")
def timed_batch(g,ops):
    t=perf_counter();rows=batch(g,ops)
    return dict(ops=len(ops),raw_write_bytes=sum(len(o.packet)for o in ops if type(o)is Write),wall_ms=(perf_counter()-t)*1000,
                source_ms=sum(r.get("source_ms",0.)for r in rows),tape_ms=sum(r.get("tape_ms",0.)for r in rows))
def reissue(law,root):
    return rebind_bank(law,root)if type(law.spec)is Bank else rebind(law)
def make_arm(w,block,regime,name,addresses,samples):
    src=KnowledgeBody(f"active-cal-{w.seed}-{name}",[i for s in w.fit+w.cal+samples for i in s.ids],SCHEMA,deep_limit=2048)
    t=perf_counter();w.install(src,w.fit,(0,1,2),"fit");w.install(src,w.cal,(0,1,2),"cal");PersistentAtlas.attach(src);g=TapeGate(src)
    build_ms=(perf_counter()-t)*1000
    t=perf_counter();_,reports,laws,_,_=train(g.tape,w.seed);base_fit_ms=(perf_counter()-t)*1000
    assert 8 in laws and laws[8].spec.family=="tt" and 17 in laws and 27 not in laws and 35 not in laws
    base=laws[8];rule=laws[17];assert base.current() and rule.current()
    baseline,groups=g.tape.arrays(8);prior=g.tape.roots[0]
    meta=dict(build_ms=build_ms,baseline_fit_ms=base_fit_ms,baseline_fit_count=len(baseline["fit"][0]),baseline_cal_count=len(baseline["validate"][0]),
              baseline_tt_heap=heap(base,{id(g.tape)}),baseline_source_check=exact_tape(g.tape,True),
              selection=[asdict(a)for a in addresses])
    # Drift scope without new evidence. Both arms have identical baseline
    # source samples; independent namespaces and qualification receipts.
    ops=drift(w,w.fit+w.cal,block,regime);meta["drift_source"]=timed_batch(g,ops)
    assert not base.current() and rule.current()
    data,_=g.tape.arrays(8);detected=detect(*baseline["fit"],*data["fit"]);assert detected==block
    t=perf_counter();before_laws,before_metrics=candidates(g.tape,base,block,prior,w.seed+1);before_ms=(perf_counter()-t)*1000
    before_choice=choose(before_laws,before_metrics,0,"strict_local")
    assert before_choice and before_choice.endswith("scope-abstain")
    before=before_laws[before_choice];assert before.current()
    meta["drift"]=dict(chosen=before_choice,methods=before_metrics,tournament_ms=before_ms,tape=exact_tape(g.tape,True),
                      fit_support=coverage(data["fit"][0],block),cal_support=coverage(data["validate"][0],block))
    before_root=g.tape.roots[0];before_mem=tape_memory(g);ops=acquisition(samples);ticket=prepare(g.tape,before,before_root,addresses,ops);meta["acquisition_source"]=timed_batch(g,ops)
    assert not before.current() and rule.current()
    # Independently exact current source inventory; no hidden outside
    # additions or changed old source allowed, passive outside is expected.
    t=perf_counter();cert=certify(g.tape,before,before_root,addresses,ticket);proof_ms=(perf_counter()-t)*1000
    t=perf_counter();new_laws,metrics,cert2=acquisition_candidates(g.tape,before,block,before_root,w.seed+2,addresses,ticket);tournament_ms=(perf_counter()-t)*1000
    assert cert==cert2;chosen=choose(new_laws,metrics,0,"strict_local");assert chosen is not None
    selected=new_laws[chosen];assert selected.current() and rule.current()
    if type(selected.spec)is Bank:assert selected.spec.check_receipts(g.tape.roots[0])
    data2,_=g.tape.arrays(8);after_mem=tape_memory(g)
    meta["acquisition"]=dict(chosen=chosen,methods=metrics,certificate=cert,proof_ms=proof_ms,tournament_ms=tournament_ms,
        fit_support=coverage(data2["fit"][0],block),cal_support=coverage(data2["validate"][0],block),
        full_fit_count=len(data2["fit"][0]),full_cal_count=len(data2["validate"][0]),source_heap_delta=after_mem["total_heap"]-before_mem["total_heap"],
        source_raw_delta=after_mem["source_raw_bytes"]-before_mem["source_raw_bytes"],tape=exact_tape(g.tape,True))
    # Positive expected plan and exact old certificate are not enough
    # when actual additional source inventory differs.
    try:certify(g.tape,before,before_root,addresses[:-1],ticket);raise AssertionError("hidden addition accepted")
    except ValueError:meta["hidden_addition_refused"]=True
    try:certify(g.tape,before,g.tape.roots[0],addresses,ticket);raise AssertionError("foreign baseline accepted")
    except ValueError:meta["wrong_root_refused"]=True
    return g,before,before_root,selected,rule,meta
def aba(g,before,before_root,selected,rule,samples,addresses,block):
    after_root=g.tape.roots[0];after_proof=selected.provenance;epoch=g.owner._atlas.epoch
    wanted={x.tag for x in samples};ids=[sid for sid in g.owner._active if any(sid.startswith(tag+"-event-")for tag in wanted)]
    assert len(ids)==len(samples)*6
    receipts=[Revoke(_receipt(g.owner._active[sid][0]))for sid in sorted(ids)]
    rev=timed_batch(g,receipts);assert not selected.current() and not before.current() and rule.current()
    assert g.tape.roots[0].sem==before.semantic and g.tape.roots[0].prov==before.provenance
    before_restored=reissue(before,before_root);assert before_restored.current() and not before.current()
    assert np.array_equal(before_restored.spec.predict(ALL),before.spec.predict(ALL),equal_nan=True)
    check1=exact_tape(g.tape,True)
    rec=timed_batch(g,acquisition(samples,revision=1));assert not before_restored.current() and not selected.current()
    assert g.tape.roots[0].sem==selected.semantic and g.tape.roots[0].prov!=after_proof
    restored=reissue(selected,after_root);assert restored.current()and not selected.current() and rule.current()
    assert np.array_equal(restored.spec.predict(ALL),selected.spec.predict(ALL),equal_nan=True)
    check2=exact_tape(g.tape,True)
    return restored,dict(revoke=rev,reacquire=rec,old_stale=True,reissued_before_scope=True,reissued_acquired=True,
        unchanged_rule_identity=True,semantic_equal_new_provenance=True,epoch_advanced=g.owner._atlas.epoch-epoch,
        all_categorical_predictions_exact=True,revoke_check=check1,reacquire_check=check2)
def run(seed,regime):
    w=World(seed);fit_cells=[s.cell for s in w.fit];cal_cells=[s.cell for s in w.cal]
    block,pre=select_domain(fit_cells,cal_cells)
    if block is None:return dict(seed=seed,regime=regime,not_underpowered=True)
    pool=pool_addresses(seed,{s.cell for s in w.fit+w.cal+w.held})
    # Selection is finished for BOTH arms before any new Sample author
    # is invoked; no labels or candidate outputs enter selection.
    planned={};selection_ms={}
    for name in ARMS:
        t=perf_counter();planned[name]=select_addresses(pool,fit_cells,cal_cells,block,name);selection_ms[name]=(perf_counter()-t)*1000
    w.fit=list(map(lambda s:filter_rule(s,block),w.fit));w.cal=list(map(lambda s:filter_rule(s,block),w.cal));w.held=list(map(lambda s:filter_rule(s,block),w.held))
    w.install(w.prefix,w.held,(0,1),"held-prefix");w.install(w.truth,w.held,(2,),"held-truth")
    state={};report={}
    for name in ARMS:
        t=perf_counter();samples=[author(w,a,block,regime)for a in planned[name]];author_ms=(perf_counter()-t)*1000
        g,before,before_root,selected,rule,meta=make_arm(w,block,regime,name,planned[name],samples)
        meta.update(selector_ms=selection_ms[name],author_ms=author_ms,hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        state[name]=(g,before,before_root,selected,rule,samples);report[name]=meta
    # No held truth changes/read until each arm independently admitted.
    for op in drift(w,w.held,block,regime,held=True):w.truth.write(op.packet,expected_prior=op.expected_prior)
    memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    x,p,q,a,rule_truth=law_facts(w,memory)
    for name in ARMS:
        g,before,before_root,selected,rule,samples=state[name]
        t=perf_counter();held=actual_read(w,memory,selected,rule,block,q,rule_truth);held_ms=(perf_counter()-t)*1000
        report[name]["held"]=held;report[name]["held_ms"]=held_ms
        current,ab=aba(g,before,before_root,selected,rule,samples,planned[name],block);report[name]["aba"]=ab
        # Exact acquired-law equality across all categorical cells already
        # proved in ABA; repeat real held API for independent source epochs.
        t=perf_counter();again=actual_read(w,memory,current,rule,block,q,rule_truth)
        assert again==held;report[name]["aba_held_ms"]=(perf_counter()-t)*1000
    return dict(seed=seed,regime=regime,predeclared_domain=block.constraints,predeclared_support=pre,budget_per_partition=BUDGET,
                metadata_only_selection=True,arms=report)
if __name__=="__main__":
    import sys
    for seed,regime in CASES:
        if len(sys.argv)>1 and seed!=int(sys.argv[1]):continue
        print(json.dumps(run(seed,regime)),flush=True)
