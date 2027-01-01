"""Fresh actual source drift, local correction controls and held retention."""
from dataclasses import replace
from collections import Counter
import json
from time import perf_counter
import numpy as np
from ..hkb.body import _receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import FEATURES,SCHEMA,request,coordinates,field as fact_field,alpha_of
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Revoke
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_fast_tape_jan01.law import train,predict,rebind,HistoryIndex,route,recover
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from .fixture import world,affected,revisions,after_state
from .patch import infer_block,compare as compare_models
CASES=((274201,"slice"),(274203,"slice"),(274207,"conditional"),(274211,"random"))

def samples(tape):
    return {c.cell:(c.part,c.alphas[0].hex(),c.receipt_proof)for c in leaves(tape.roots[0])}
def batch(g,operations):
    out=[]
    for i in range(0,len(operations),60):
        start=perf_counter();m=g.transact(operations[i:i+60])
        out.append(dict(total_ms=(perf_counter()-start)*1000,**m))
    return out
def law_facts(w,memory):
    cells=[];before=[];truth=[];alpha=[];rule_truth={}
    for i,s in enumerate(w.held):
        req=request(s);a=route(w.prefix,req.first);b=route(w.prefix,req.second);rec=recover(memory,req.second)
        assert a is not None and b is not None and rec is not None
        cell=coordinates(a.row,b.row,req.target,w.prefix.roles);assert cell==req.cell
        output=fact_field(factual(w.truth,_probe(req.target)));p=rec[0][8][1];q=output[8][1]
        cells.append(cell);before.append(p);truth.append(q);alpha.append(alpha_of(p,q))
        if 17 in output:rule_truth[i]=output[17][1]
    return np.array(cells),np.array(before),np.array(truth),np.array(alpha),rule_truth
def held_models(laws,base,block,x,p,q,alpha):
    out={};inside=block.mask(x);old=base.spec.predict(x)
    for k,l in laws.items():
        assert l.current();pred=l.spec.predict(x);valid=np.isfinite(pred)&(pred>=0)&(pred<=1)
        vals=np.zeros_like(q);vals[valid]=(1-pred[valid,None])*p[valid]+pred[valid,None]*np.roll(p[valid],1,axis=1)
        stats={}
        for name,mask in (("inside",inside),("outside",~inside)):
            good=mask&valid;e=np.max(np.abs(vals[good]-q[good]),axis=1);ae=np.abs(pred[good]-alpha[good])
            stats[name]=dict(n=int(mask.sum()),predicted=int(good.sum()),near_exact=int((e<1e-6).sum()),
                field_max=float(e.max())if len(e)else None,alpha_mae=float(ae.mean())if len(ae)else None,
                outside_exact=int(np.count_nonzero(pred[good]==old[good]))if name=="outside"else None)
        out[k]=stats
    return out
def actual_read(w,memory,selected,rule,block,truth,rule_truth):
    hist=HistoryIndex.issue(w.prefix);counts={"inside":Counter(),"outside":Counter(),"rule":Counter(),"negative":Counter()}
    errors={"inside":[],"outside":[],"rule":[]}
    for i,s in enumerate(w.held):
        req=request(s);inside=bool(block.mask(np.array([s.cell]))[0]);label="inside"if inside else "outside"
        r=predict(memory,req,8,selected,hist);counts[label][r.status]+=1
        assert not r.execution_permitted
        if r.status=="hypothesis":
            assert len(r.source_pins)==4 and r.level is None
            errors[label].append(float(np.max(np.abs(np.array(r.weights)-truth[i]))))
        rr=predict(memory,req,17,rule,hist);counts["rule"][rr.status]+=1
        assert not rr.execution_permitted
        if rr.status=="hypothesis":
            assert i in rule_truth;errors["rule"].append(float(np.max(np.abs(np.array(rr.weights)-rule_truth[i]))))
        for f in (27,35):
            neg=predict(memory,req,f,None,hist);counts["negative"][neg.status]+=1;assert neg.weights is None and not neg.execution_permitted
    return {k:dict(statuses=dict(v),near_exact=sum(x<1e-6 for x in errors.get(k,[])),max_error=max(errors[k])if errors.get(k)else None)for k,v in counts.items()}
def exception(w,memory,law,block):
    # Outside-domain hypothesis always available even random drift scope.
    s=next(s for s in w.held if not bool(block.mask(np.array([s.cell]))[0]));req=request(s);o=w.prefix
    before=predict(memory,req,8,law,HistoryIndex.issue(o));assert before.status=="hypothesis"
    p=np.array(s.states[2][8]);after=dict(s.states[3]);after[8]=tuple(map(float,.1*p+.9*np.roll(p,1)))
    def packet(grp):return paired(s.tag+"-local-exception","exception-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],after,place=("lab",s.context,s.time))
    red=o.write(packet("red"));blue=o.write(packet("blue"));memory=memory.refresh()
    fact=predict(memory,req,8,law,HistoryIndex.issue(o));assert fact.status=="observed_fact" and np.max(np.abs(np.array(fact.weights)-after[8]))<1e-8
    o.revoke(red.receipt);o.revoke(blue.receipt);memory=memory.refresh()
    gone=predict(memory,req,8,law,HistoryIndex.issue(o));assert gone.status!="hypothesis" and gone.weights is None
    return dict(acquired=fact.status,revoked=gone.status,no_action=not fact.execution_permitted and not gone.execution_permitted)
def run(seed,regime):
    w=world(seed,regime);PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration)
    baseline_check=exact_tape(g.tape,True)
    _,reports,chosen,tentative,_=train(g.tape,seed)
    out=dict(seed=seed,regime=regime,baseline_check=baseline_check,
             baseline={str(f):dict(family=l.spec.family,rank=l.spec.rank,cal_mae=l.cal_mae,cal_max=l.cal_max)for f,l in chosen.items()})
    if 8 not in chosen or 17 not in chosen or chosen[8].spec.family!="tt":
        out["status"]="baseline unqualified";return out
    old=chosen[8];rule=chosen[17];assert 27 not in chosen and 35 not in chosen
    prior_root=g.tape.roots[0];old_samples=samples(g.tape);initial,groups=g.tape.arrays(8);old_rule_roots=g.tape.roots_for(17);old_random=g.tape.roots_for(27)
    op=revisions(w,w.fit+w.cal,regime,1,0);out["drift_batches"]=batch(g,op)
    assert not old.current() and rule.current() and rebind(rule)is rule and g.tape.roots_for(17)==old_rule_roots
    assert g.tape.roots_for(27)[0]==old_random[0]
    out["drift_check"]=exact_tape(g.tape,True)
    now,_=g.tape.arrays(8);block,detect=infer_block(*initial["fit"],*now["fit"])
    assert all(bool(block.mask(np.array([s.cell]))[0])==affected(s.cell,regime)for s in w.fit+w.cal+w.held)
    new_samples=samples(g.tape)
    for cell,value in old_samples.items():
        if not bool(block.mask(np.array([cell]))[0]):assert new_samples[cell]==value
    out["block"]=dict(constraints=block.constraints,detected=detect,outside_receipts_exact=True,rule_identity_retained=True,
                      random_semantic_unchanged=True,changed_sources=len(op))
    laws,methods,selected=compare_models(g.tape,old,block,seed,prior_root)
    assert selected is not None and laws[selected].current()
    chosen_law=laws[selected];out["methods"]=methods;out["selected"]=selected
    # Held truth source revisions only after all law admission/model choice.
    for o in revisions(w,w.held,regime,1,0,held=True):w.truth.write(o.packet,expected_prior=o.expected_prior)
    memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    x,p,q,alpha,rule_truth=law_facts(w,memory)
    out["held_controls"]=held_models(laws,old,block,x,p,q,alpha)
    out["held_actual"]=actual_read(w,memory,chosen_law,rule,block,q,rule_truth)
    # Actual source revoke within changed fit block; invalidate chosen
    # capability, re-estimate from surviving qualified samples.
    s=next(s for s in w.fit if affected(s.cell,regime));sid=s.tag+"-event-2.fit-red"
    g.transact([Revoke(_receipt(w.calibration._active[sid][0]))])
    assert not chosen_law.current() and rule.current()
    out["revoke_check"]=exact_tape(g.tape,True)
    newlaws,newmethods,newselected=compare_models(g.tape,old,block,seed,prior_root)
    assert newselected is not None
    out["after_revoke"]=dict(selected=newselected,methods=newmethods,held=held_models(newlaws,old,block,x,p,q,alpha))
    # Acquired exception on distinct held prefix owner: source facts win
    # regardless of chosen conditional law, then tombstone suppresses fallback.
    out["exception"]=exception(w,memory,newlaws[newselected],block)
    # True source revision restore; revoked source reacquired at next revision.
    out["restore_batches"]=batch(g,revisions(w,w.fit+w.cal,regime,2,1,restore=True))
    out["restore_check"]=exact_tape(g.tape,True)
    assert g.tape.roots_for(8)[0]==old.semantic and not old.current() and rule.current()
    restored=rebind(old);assert restored.spec is old.spec and restored.current()
    out["restore"]=dict(old_stale=True,same_spec=True,rule_exact_identity=True,provenance_changed=old.provenance!=restored.provenance)
    out["status"]="complete";return out

if __name__=="__main__":
    for seed,regime in CASES:print(json.dumps(run(seed,regime)),flush=True)
