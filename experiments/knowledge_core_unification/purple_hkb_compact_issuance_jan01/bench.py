"""Paired exact source/generation/old-protection comparison, standard + fresh churn."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json
from ..hkb.bound_world import world,report
from ..hkb.contract import encode
from ..hkb.body import _receipt
from ..hkb.superposition import Memory
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_complete_issuance_jan01.complete import _source_inventory,CompleteSeal
from ..purple_hkb_delta_issuance_jan01.issuance import Gate as Old,Write,Revoke
from ..purple_hkb_delta_issuance_jan01 import directory as od
from ..purple_hkb_delta_issuance_jan01.bench import CASES
from .issuance import Gate as New
from . import directory as nd
from .accounting import sizes,wire,heap

def ms(start):return (perf_counter()-start)*1000

def run(seed,n,width,kind,fresh=False):
    a=world(seed,n,reserved=("duplicate",));b=world(seed,n,reserved=("duplicate",))
    codec=Memory if kind=="stock" else HybridMemory
    ma=codec.acquire(a.body,("sense",),width=width,seed=seed)
    mb=codec.acquire(b.body,("sense",),width=width,seed=seed)
    if (seed//2)%2:
        t=perf_counter();new=New(mb,b.body);new_boot=ms(t)
        t=perf_counter();old=Old(ma,a.body);old_boot=ms(t)
    else:
        t=perf_counter();old=Old(ma,a.body);old_boot=ms(t)
        t=perf_counter();new=New(mb,b.body);new_boot=ms(t)
    pair=(old,new) if not (seed//2)%2 else (new,old)
    out=dict(seed=seed,n=n,width=width,kind=kind,fresh=fresh,steps=[],rollback=[],
             boot=dict(old_ms=old_boot,new_ms=new_boot,old_heap=sizes(old),new_heap=sizes(new),old_wire=wire(old),new_wire=wire(new)))
    assert od.seal(old.issued.root)==nd.seal(new.issued.root)
    oldroot=od.records(old.issued.root)
    def step(label,ops):
        nonlocal oldroot
        before=oldroot
        durations={};pending_sizes={};post_sizes={}
        for gate in pair:
            t=perf_counter();plan=gate.prepare(gate.issued,ops);delta=gate.commit(plan);source=ms(t)
            t=perf_counter();m=gate.issued.memory.refresh();refresh=ms(t)
            pending_sizes[gate]=sizes(gate,(m,))
            t=perf_counter();result=gate.issue(m,delta);issue=ms(t)
            durations[gate]=dict(source=source,refresh=refresh,issue=issue,total=source+refresh+issue)
            post_sizes[gate]=dict(heap=sizes(gate),wire=wire(gate))
        o=old.issued;c=new.issued
        actual=_source_inventory(b.body,("sense",))
        rows=od.records(o.root);other=nd.records(c.root)
        expected={k:(hex(slot.mask),slot.proof) for k,(slot,field) in actual.items()}
        assert rows==other==expected and o.count==c.count==len(rows)
        assert od.seal(o.root)==nd.seal(c.root) and o.memory.generation==c.memory.generation
        fa=CompleteSeal.issue(c.memory,b.body)
        pin=sha256(encode([(k,mask,proof) for k,(mask,proof) in sorted(rows.items())])).hexdigest()
        assert pin==fa.directory_pin
        oldroot=rows
        out["steps"].append(dict(label=label,ops=len(ops),slots=o.count,source_root=od.seal(o.root),full_pin=pin,
             protected=sum(rows.get(k)==v for k,v in before.items()),changed=sum(rows.get(k)!=v for k,v in before.items()),
             old=durations[old],new=durations[new],old_pending=pending_sizes[old],new_pending=pending_sizes[new],
             old_post=post_sizes[old],new_post=post_sizes[new]))
    def rollback(label,ops):
        for gate in pair:
            prior=gate.issued;root=prior.root;old_epoch=prior.epoch
            before=sizes(gate);t=perf_counter();plan=gate.prepare(prior,ops)
            try:gate.commit(plan);raise AssertionError("partial commit accepted")
            except ValueError:pass
            elapsed=ms(t)
            assert gate.issued is prior and prior.current() and prior.root is root and prior.epoch==old_epoch
            after=sizes(gate)
            out["rollback"].append(dict(label=label,gate=type(gate).__module__,ms=elapsed,before=before,after=after))
        assert od.seal(old.issued.root)==nd.seal(new.issued.root)
    who="held-1";same_mask={k:(.2,.3,.5) for k in a.states[who]}
    ops=[Write(report("obs-"+who,g,who,same_mask,revision=1),0) for g in ("red","blue")]
    rollback("partial source CAS", [ops[0],replace(ops[1],expected_prior=99)])
    step("same-mask revision",ops)
    step("changed-mask revision",[Write(report("obs-"+who,g,who,a.states["held-2"],revision=2),1) for g in ("red","blue")])
    step("new duplicate",[Write(report("new-duplicate",g,"duplicate",a.states["held-0"]),None) for g in ("red","blue")])
    step("revoke duplicate",[Revoke(_receipt(a.body._active[sid][0])) for sid in ("new-duplicate.red","new-duplicate.blue")])
    step("cross-context conflicting group",[Write(report("obs-"+who,"green",who,a.states["held-2"],place=("lab","south",7)),None)])
    step("revoke cross-context group",[Revoke(_receipt(a.body._active["obs-"+who+".green"][0]))])
    if fresh:
        # Wide source revisions/revocations, then reintroduce the tombstoned
        # exact sources at their next real CAS revisions. No reset identity.
        names=[f"held-{i}" for i in range(3,27)]
        ops=[Write(report("obs-"+w,g,w,a.states[f"held-{(i+29)%n}"],revision=1),0) for i,w in enumerate(names) for g in ("red","blue")]
        rollback("wide partial CAS",ops[:-1]+[replace(ops[-1],expected_prior=99)])
        step("wide 48-source revision",ops)
        revoke=[Revoke(_receipt(a.body._active["obs-"+w+"."+g][0])) for w in names for g in ("red","blue")]
        step("wide 48-source revoke",revoke)
        step("wide 48-source reacquire",[Write(report("obs-"+w,g,w,a.states[w],revision=2),1) for w in names for g in ("red","blue")])
    return out

if __name__=="__main__":
    import sys
    cases=([(c,kind,False) for c in CASES for kind in ("stock","hybrid")] if len(sys.argv)==1 else
        [(c,kind,True) for c,kind in [((269101,96,256),"stock"),((269103,512,512),"hybrid"),((269107,1024,512),"hybrid")]])
    for c,kind,fresh in cases:
        print(json.dumps(run(*c,kind,fresh)),flush=True)
