"""Actual pinned native readout component bank round-trip, no Flat or checkpoints.

This entry point uses a fresh disposable DendriticPlateauMatrixReadout only.
Source literal spans are A2939 declarations; q and source-byte IDs are
constructive fixture inputs, no training answers, no acquired checkpoint.
Restores four fields in place on that same component after a real native MERGE.
No file writes, no generic checkpoint loader, no full organism restart claim.
"""
import hashlib,json,resource,time
from pathlib import Path
import numpy as np
import torch

import reference
import capsule
import pilot_scope
import role_source_panel as rp
import reader
import writer
import ziwago.cognition.language.readout as readout_source
import ziwago.cognition.language.parts.banks as banks_source
import ziwago.cognition.language.parts.readout_math as math_source
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.organism.trainer_handoff import data_sha256

PINS={
    pilot_scope:"cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa",
    rp:"500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd",
    reader:"b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40",
    writer:"b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f",
    readout_source:"0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519",
    banks_source:"dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294",
    math_source:"a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f",
    reference:"5495b33bd167e0a2ea0193e272caf36e7934751e0bc3be838c1234317aa276db",
    capsule:"53dcdc48f8dbf62d59f70ae622485e7b8994b495a952a56c6461ae685d328e3e",
}
FIELDS=capsule.FIELDS
def H(b):return hashlib.sha256(b).digest()
def owner_state(ro):return bytes.fromhex(data_sha256(ro.export_state_dict()))
def nonbank(ro):
    return bytes.fromhex(data_sha256({k:v for k,v in ro.export_state_dict().items() if k not in FIELDS}))
def trace(ro):
    return bytes.fromhex(data_sha256(dict(trace=ro.w_episode_trace,
        lengths=ro.w_episode_trace_len,links=dict(ro.w_ca3_episode_links),
        max_pos=ro.max_pos,d_vec=ro.d_vec,threshold=float(ro.apical_min_resonance))))
def arrays(ro):
    return tuple(getattr(ro,k).detach().numpy() for k in FIELDS)
def ids(ro):return tuple(id(getattr(ro,k)) for k in FIELDS)
def install_initial(ro,bank):
    # Fresh fixture setup only, before immutable capsule anchor.
    for k in FIELDS:setattr(ro,k,getattr(bank,k).detach().clone())
def checked_copy(ro,values,inject=False):
    """Test-local explicit four-field copy, not a general/native restore API.

    No owner or active lease outside this local fixture; all native target
    tensor shape/dtype/device checks precede any copy. Failure restores the
    four prior bytes on the same tensor objects, not their mutation versions.
    """
    live=tuple(getattr(ro,k) for k in FIELDS)
    incoming=tuple(torch.from_numpy(a.copy()) for a in values)
    assert all(t.device.type=="cpu" and t.dtype==v.dtype==torch.float32 and t.shape==v.shape
              and t.is_contiguous() and not t.requires_grad for t,v in zip(live,incoming))
    old=tuple(t.detach().clone() for t in live)
    with torch.no_grad():
        try:
            for i,(t,v) in enumerate(zip(live,incoming)):
                t.copy_(v)
                if inject and i==1:raise RuntimeError("after-second-field injected failure")
            assert all(t.numpy().tobytes()==v.numpy().tobytes() for t,v in zip(live,incoming))
        except BaseException:
            for t,v in zip(live,old):t.copy_(v)
            raise
def observe(ro,scope,rows):
    result=[]
    with reader.ReadLease(ro,scope,rows) as lease:
        for i,row in enumerate(rows):
            q=torch.from_numpy(row.query.copy())
            d=lease.cleanup(ro,row.receipt.raw.decode("utf-8"),row.receipt,q)
            assert d.authority and d.receipt is not None and d.receipt.row==i
            assert not d.execution_permitted
            result.append((i,d.receipt.score,data_sha256(d.vector)))
    return tuple(result)
def main():
    for m,h in PINS.items():
        assert hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h,m.__file__
    torch.set_num_threads(1);torch.manual_seed(2931);start=time.monotonic()
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=2931)
    reg=pilot_scope.Registry()
    chosen={"train-0-0-giver-0","train-0-0-receiver-0","train-0-1-giver-0","train-0-1-receiver-0"}
    events=rp.panel()
    for e in events:
        for o in e.occurrences:reg.add(rp.receipt(e,o,pilot_scope.LiteralOccurrence))
    scope=pilot_scope.PilotScope(ro,reg,capacity=16)
    bank=pilot_scope.capture_bank(ro);rows=()
    for e in events:
        if e.source_id not in chosen:continue
        occ=rp.receipt(e,e.selected(),pilot_scope.LiteralOccurrence)
        q=np.zeros(64,np.float32);q[len(rows)%2]=1.
        stage=scope.stage(ro,bank,rows,occ,q,list(occ.raw[occ.start:occ.end]),[],1.)
        assert stage is not None and stage.status=="APPEND"
        assert scope.validate_stage(ro,bank,rows,stage)
        bank,rows=stage.bank,stage.rows
    assert len(rows)==4
    install_initial(ro,bank)
    native_bank=bytes.fromhex(pilot_scope.capture_bank(ro).digest())
    assert capsule.native_bank_digest(len(rows),arrays(ro))==native_bank
    # Pins represent this exact qualified component and externally supplied source
    # evidence. No claim these are authentic authority beyond this fixture.
    a=reference.Anchor(H(b"fresh component lineage"),H(b"pinned component source"),
        bytes.fromhex(PINS[pilot_scope]),bytes.fromhex(PINS[reader]),H(b"literal byte fixture, not BPE"),
        native_bank,trace(ro))
    cap=capsule.encode(a,reg,rows,arrays(ro),capacity=16)
    pub=capsule.Publication(a.lineage,0,bytes(32),cap.sha,nonbank(ro))
    expected=owner_state(ro);bank_ids=ids(ro);rng=torch.get_rng_state().clone()
    observed=observe(ro,scope,rows)
    assert owner_state(ro)==expected
    # Actual native singleton MERGE changes SDR/salience/usage but never row identity.
    r=rows[0];stage=scope.stage(ro,pilot_scope.capture_bank(ro),rows,r.receipt,r.query.copy(),[71],[],2.)
    assert stage is not None and stage.status=="MERGE" and scope.validate_stage(
        ro,pilot_scope.capture_bank(ro),rows,stage)
    assert stage.rows is rows
    # Retire the only scope before the controlled bank write.
    scope.close()
    checked_copy(ro,tuple(getattr(stage.bank,k).detach().numpy() for k in FIELDS))
    changed=owner_state(ro)
    assert changed!=expected and nonbank(ro)==pub.owner and ids(ro)==bank_ids
    view,rebuilt=capsule.view_capsule(cap,pub,a,reg,None,current_owner=nonbank(ro),
        current_trace=trace(ro),trusted_row_type=pilot_scope.PoleRow)
    try:checked_copy(ro,view,inject=True);raise AssertionError("injection did not fire")
    except RuntimeError as err:assert str(err)=="after-second-field injected failure"
    assert owner_state(ro)==changed and ids(ro)==bank_ids
    checked_copy(ro,view)
    assert owner_state(ro)==expected and ids(ro)==bank_ids and torch.equal(torch.get_rng_state(),rng)
    assert bytes.fromhex(pilot_scope.capture_bank(ro).digest())==native_bank
    scope2=pilot_scope.PilotScope(ro,reg,capacity=16)
    assert observe(ro,scope2,rebuilt)==observed
    scope2.close()
    assert owner_state(ro)==expected
    print(json.dumps(dict(status="ACTUAL_DISPOSABLE_READOUT_COMPONENT_ROUNDTRIP_PASS",
        native_rows=4,distinct_geometry=2,actual_merge=True,same_tensor_objects=True,
        exact_owner_export_before=expected.hex(),changed_export=changed.hex(),
        exact_restored_export=owner_state(ro).hex(),exact_native_bank_sha=native_bank.hex(),
        actual_scoped_queries=4,rollback_injected=True,trace_unchanged=True,
        no_trace_payload=True,capsule_bytes=len(cap.bank),manifest_bytes=len(cap.manifest.commitment_bytes()),
        root_rng_unchanged=True,seconds=time.monotonic()-start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        full_flat_restart=False,release_permitted=False)),flush=True)
if __name__=="__main__":main()
