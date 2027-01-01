"""Fresh worlds with distinct sequential domains, source overlap and negative drift."""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter
import resource
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_local_tt_jan01.bench import batch,law_facts,held_models,actual_read
from ..purple_hkb_local_tt_jan01.patch import Block,infer_block
from .bank import compare,Bank,rebind_bank
STAGES=(Block(((1,(0,)),)),Block(((1,(2,)),)),Block(((0,(0,1)),(1,(0,)))),Block(((1,(1,)),)))
def alpha(w,cell,stage):
    if stage==3:
        b=int.from_bytes(sha256(str((w.seed,cell,stage)).encode()).digest()[:8],"big")
        return .1+.8*b/(2**64-1)
    angle=(.63,1.17,-.87)[stage];R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    z=np.array([1.,0.])
    for i,j in enumerate(cell):
        m=w.oracle_matrices[i][j]
        if i==1:m=R@m
        z=z@m
    return .5+.4*z[0]
def packets(w,samples,stage,rev,*,held=False,chosen=None,restore_stage=None):
    out=[]
    for s in samples:
        if not STAGES[stage].contains(s.cell) or (chosen is not None and s.tag!=chosen):continue
        old=rev.get(s.tag,0);new=old+1
        state=dict(s.states[3])
        if restore_stage is None:a=alpha(w,s.cell,stage)
        else:a=alpha(w,s.cell,restore_stage)
        p=np.array(s.states[2][8]);state[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
        prefix="held-truth"if held else("fit"if s.partition=="fit"else"cal")
        for group in ("red","blue"):
            out.append(Write(paired(s.tag+"-event-2",prefix+"-"+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],state,
                                    place=("lab",s.context,s.time),revision=new),old))
        rev[s.tag]=new
    return out
def run(seed,prefer_bank=False):
    w=World(seed)
    # Rule has independent receipt coverage in context3 only; this is small
    # (about 120 fit,32 cal), use no promise of admission if unqualified.
    def filtered(s):
        return s if s.cell[1]==3 else replace(s,states=tuple({f:p for f,p in x.items()if f!=17}for x in s.states))
    w.fit=list(map(filtered,w.fit));w.cal=list(map(filtered,w.cal));w.held=list(map(filtered,w.held));w.initial();w.extend()
    PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration);_,reports,laws,_,_=train(g.tape,seed)
    assert 8 in laws and laws[8].spec.family=="tt" and 27 not in laws and 35 not in laws
    old=laws[8];rule=laws.get(17);memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    rev={};held_rev={};stages=[]
    for stage,block in enumerate(STAGES):
        initial,_=g.tape.arrays(8);root=g.tape.roots[0]
        if type(old.spec)is Bank:assert old.spec.check_receipts(root)
        ops=packets(w,w.fit+w.cal,stage,rev);tx=batch(g,ops)
        assert not old.current()
        if rule is not None:assert rule.current()
        now,_=g.tape.arrays(8);detected,info=infer_block(*initial["fit"],*now["fit"])
        assert detected==block,(detected,block)
        started=perf_counter();new,methods,chosen=compare(g.tape,old,detected,root,seed+stage);compare_ms=(perf_counter()-started)*1000
        if prefer_bank and stage<=1 and "flat-slice" in new:chosen="flat-slice"
        row=dict(stage=stage,changed_sources=len(ops),source_ms=sum(x["total_ms"]for x in tx),compare_wall_ms=compare_ms,rss_highwater_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,block=detected.constraints,methods=methods,chosen=chosen,tape=exact_tape(g.tape,True),
                 rule_same=rule is None or rule.current())
        if chosen is None:
            row["failed_local_and_full"]=True;stages.append(row);break
        selected=new[chosen];assert selected.current() and old.intact() and not old.current()
        if type(selected.spec)is Bank:assert selected.spec.check_receipts(g.tape.roots[0])
        for o in packets(w,w.held,stage,held_rev,held=True):w.truth.write(o.packet,expected_prior=o.expected_prior)
        x,p,q,a,rule_truth=law_facts(w,memory)
        row["held"]=held_models(new,old,block,x,p,q,a)
        row["actual"]=actual_read(w,memory,selected,rule,block,q,rule_truth)
        stages.append(row)
        old=selected
    # Revoke/reacquire same exact source tensor value with changed Pin/ABA.
    if len(stages)==len(STAGES) and stages[-1]["chosen"] is not None:
        s=next(s for s in w.fit if STAGES[3].contains(s.cell));root=g.tape.roots[0];prior=old
        sid=s.tag+"-event-2.fit-red";g.transact([Revoke(_receipt(w.calibration._active[sid][0]))])
        assert not prior.current();nowroot=g.tape.roots[0]
        # Same-scope correction may recover after revoke but must never
        # auto-reactivate prior stale Law during same-semantic ABA.
        laws2,methods2,choice2=compare(g.tape,prior,STAGES[3],root,seed+99)
        ops=packets(w,[s],3,rev,chosen=s.tag);batch(g,ops)
        assert g.tape.roots[0].sem==root.sem and not prior.current()
        if choice2 is not None:assert not laws2[choice2].current()
        restored=rebind_bank(prior,root)
        assert restored.current() and not prior.current() and restored.spec.base is prior.spec.base
        assert np.array_equal(restored.spec.predict(x),prior.spec.predict(x),equal_nan=True)
        stages[-1]["aba"]=dict(revoke_choice=choice2,revoke_methods=methods2,semantic_restored=True,old_stale=True,explicit_scope_rebind=True,

                                final_tape=exact_tape(g.tape,True))
    return dict(seed=seed,prefer_bank=prefer_bank,stages=stages)
if __name__=="__main__":
    import sys
    for s,p in ((275231,False),(275233,True)):
        if len(sys.argv)>1 and s!=int(sys.argv[1]):continue
        print(json.dumps(run(s,p)),flush=True)
