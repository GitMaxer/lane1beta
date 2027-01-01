"""Actual HKB/Atlas full versus delta issuance; identical source mutations."""
from hashlib import sha256
import json,time
from .issuance import Gate,Write,Revoke
from .inventory import validate_atlas_inventory
from .directory import records
from ..hkb.bound_world import world,report,HOME
from ..hkb.contract import encode
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_complete_issuance_jan01.complete import _blocks
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory

CASES=((268301,48,256),(268303,48,512),(268307,192,256),(268309,192,512),
       (268313,512,256),(268317,512,512))

def run(seed,n,width,kind):
    a=world(seed,n,reserved=("duplicate",));b=world(seed,n,reserved=("duplicate",))
    codec=Memory if kind=="stock" else HybridMemory
    ma=codec.acquire(a.body,("sense",),width=width,seed=seed)
    mb=codec.acquire(b.body,("sense",),width=width,seed=seed)
    start=time.perf_counter();validate_atlas_inventory(a.body);helper_boot=(time.perf_counter()-start)*1e3
    start=time.perf_counter();fa=CompleteSeal.issue(ma,a.body);full_boot=(time.perf_counter()-start)*1e3
    start=time.perf_counter();gate=Gate(mb,b.body);delta_boot=(time.perf_counter()-start)*1e3
    out=dict(seed=seed,n=n,width=width,kind=kind,initial_slots=fa.count,initial_pages=len(_blocks(ma)),
             full_boot_ms=full_boot,full_strict_boot_ms=full_boot+helper_boot,delta_boot_ms=delta_boot,steps=[])
    assert fa.count==gate.issued.count
    receipts={}
    # Same immutable packets; true source revisions on independent owner copies.
    def step(label,ops):
        nonlocal ma,mb,fa
        start=time.perf_counter()
        for op in ops:
            if type(op)is Write:a.body.write(op.packet,expected_prior=op.expected_prior)
            else:a.body.revoke(op.receipt)
        full_source=(time.perf_counter()-start)*1e3
        start=time.perf_counter();ma=ma.refresh();full_refresh=(time.perf_counter()-start)*1e3
        start=time.perf_counter();validate_atlas_inventory(a.body);full_helper=(time.perf_counter()-start)*1e3
        start=time.perf_counter();fa=CompleteSeal.issue(ma,a.body);full_issue=(time.perf_counter()-start)*1e3
        start=time.perf_counter();plan=gate.prepare(gate.issued,ops);pending=gate.commit(plan)
        delta_source=(time.perf_counter()-start)*1e3
        start=time.perf_counter();mb=mb.refresh();delta_refresh=(time.perf_counter()-start)*1e3
        start=time.perf_counter();issued=gate.issue(mb,pending);delta_issue=(time.perf_counter()-start)*1e3
        # Diagnostic full source scan outside timing, and exact original full digest.
        actual=_source_inventory(b.body,("sense",))
        rows=records(issued.root)
        expected={k:(hex(slot.mask),slot.proof) for k,(slot,field) in actual.items()}
        assert rows==expected and issued.count==fa.count==len(rows)
        full_pin=sha256(encode([(k,mask,proof) for k,(mask,proof) in sorted(rows.items())])).hexdigest()
        assert full_pin==fa.directory_pin
        out["steps"].append(dict(label=label,slots=issued.count,pages=len(_blocks(mb)),complete_pin=full_pin,
          full_source_ms=full_source,full_refresh_ms=full_refresh,full_issue_ms=full_issue,full_inventory_helper_ms=full_helper,
          delta_source_with_witness_ms=delta_source,delta_refresh_ms=delta_refresh,delta_issue_ms=delta_issue,
          full_total_ms=full_source+full_refresh+full_issue,full_strict_total_ms=full_source+full_refresh+full_issue+full_helper,delta_total_ms=delta_source+delta_refresh+delta_issue,
          **issued.metrics))
    who="held-1";same_mask={k:(.2,.3,.5) for k in a.states[who]}
    step("same-mask revision",[Write(report("obs-"+who,g,who,same_mask,revision=1),0) for g in ("red","blue")])
    # New mask may change page capacity/layout; use a different verified source state.
    step("changed-mask revision",[Write(report("obs-"+who,g,who,a.states["held-2"],revision=2),1) for g in ("red","blue")])
    step("new duplicate",[Write(report("new-duplicate",g,"duplicate",a.states["held-0"]),None) for g in ("red","blue")])
    # Actual receipt pins deterministic with same source namespace across owners.
    source_ids=("new-duplicate.red","new-duplicate.blue")
    from ..hkb.body import _receipt
    actual_receipts=[_receipt(a.body._active[sid][0]) for sid in source_ids]
    step("revoke duplicate",[Revoke(p) for p in actual_receipts])
    step("cross-context conflicting group",[Write(report("obs-"+who,"green",who,a.states["held-2"],place=("lab","south",7)),None)])
    pin=_receipt(a.body._active["obs-"+who+".green"][0])
    step("revoke cross-context group",[Revoke(pin)])
    return out

if __name__=="__main__":
    print(json.dumps([run(*c,kind) for c in CASES for kind in ("stock","hybrid")],indent=2))
