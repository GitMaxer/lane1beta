import hashlib
import pytest,torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture,restore_into,reconstruct
from tools.probes.deep_research.owner_archive.durable_owner_history import pack
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard

SCOPE='a'*64

def owner(density=.3,seed=7):
    s=GenesisSynapse(8,16,USSynapseCfg(density=density),seed=seed);s.externally_clocked=True;s.learning_enabled=False;return s

def head(s):return data_sha256(export_runtime_tree(s))
def state(s):return head(s),vars(s),s.mask,s.cfg

def unchanged(s,old):
    assert head(s)==old[0] and vars(s) is old[1] and s.mask is old[2] and s.cfg is old[3]

def advance(s,i=1):s.advance_time(.1,s_pre=torch.full((8,),i*.12),decay_weights=False,plasticity_enabled=False)
def bind(s,artifact,*,index=None,cap=guard.MAX_OWNER_BYTES):
    layout=None
    if type(artifact) is not str:
        layout=guard.tensor_layout_sha256(reconstruct(artifact,SCOPE,artifact.receipt_sha256));artifact=artifact.receipt_sha256
    return guard.bind_owner_restore(s,expected_head_sha256=head(s),scope=SCOPE,artifact_sha256=artifact,expected_runtime_source_sha256=runtime_source_sha256(),frame_index=index,source_layout_sha256=layout,max_owner_bytes=cap)


def test_configuration_stale_head_and_distinct_same_value_refused_before_mutation():
    source=owner();advance(source);z=capture(source,SCOPE);bad=owner(.6,8);old=state(bad);b=bind(bad,z)
    with pytest.raises(ValueError,match='configuration'):restore_into(bad,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(bad,old);assert not b.consumed
    a=owner();foreign=owner();b=bind(a,z);old=state(foreign)
    with pytest.raises(ValueError,match='wrong receiver'):restore_into(foreign,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(foreign,old);advance(a,2);old=state(a)
    with pytest.raises(ValueError,match='stale receiver'):restore_into(a,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(a,old)
    with pytest.raises(ValueError,match='wrong receiver'):restore_into(a,z,SCOPE,z.receipt_sha256)
    unchanged(a,old)


@pytest.mark.parametrize('split',[False,True])
def test_bound_archived_frame_and_mutation_refusal(split):
    a=owner();zs=[]
    for i in (1,2,3):advance(a,i);zs.append(capture(a,SCOPE))
    blob=pack(zs,SCOPE,split=split);digest=hashlib.sha256(blob).hexdigest();r=owner();old=state(r);b=bind(r,digest,index=1)
    for altered,j in [(blob,0),(blob[:-1]+bytes([blob[-1]^1]),1)]:
        with pytest.raises(ValueError):guard.restore_archive_into(r,altered,j,binding=b)
        unchanged(r,old);assert not b.consumed
    rng=torch.random.get_rng_state().clone();assert guard.restore_archive_into(r,blob,1,binding=b) is r
    assert b.consumed and head(r)==zs[1].full_sha256 and torch.equal(torch.random.get_rng_state(),rng)
    old=state(r)
    with pytest.raises(ValueError,match='consumed'):guard.restore_archive_into(r,blob,1,binding=b)
    unchanged(r,old)


def test_budget_and_hidden_field_fail_closed():
    a=owner();z=capture(a,SCOPE);r=owner();old=state(r)
    with pytest.raises(ValueError,match='budget'):bind(r,z,cap=32)
    unchanged(r,old);r.private_callback=lambda:None
    with pytest.raises(ValueError,match='unsupported isolated'):bind(r,z)
    assert r.private_callback is not None


@pytest.mark.parametrize('when',['stage','commit'])
def test_injected_failure_old_dictionary_tensor_identity_and_rng_preserved(monkeypatch,when):
    a=owner();advance(a);z=capture(a,SCOPE);r=owner();b=bind(r,z);old=state(r);rng=torch.random.get_rng_state().clone()
    if when=='stage':
        native=guard.load_runtime_tree
        def fail(o,*args,**kwargs):
            assert o is None
            staged=native(o,*args,**kwargs);staged.u_syn.zero_();raise RuntimeError('injected stage')
        monkeypatch.setattr(guard,'load_runtime_tree',fail)
    else:
        native=guard._snapshot
        def fail(o,*args,**kwargs):
            if o is r and vars(o) is not old[1]:raise RuntimeError('injected post-swap')
            return native(o,*args,**kwargs)
        monkeypatch.setattr(guard,'_snapshot',fail)
    with pytest.raises(RuntimeError,match='injected'):restore_into(r,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(r,old);assert not b.consumed and torch.equal(torch.random.get_rng_state(),rng)
    monkeypatch.undo();restore_into(r,z,SCOPE,z.receipt_sha256,binding=b)
    assert b.consumed and head(r)==z.full_sha256


def test_same_logical_bytes_changed_alias_layout_is_stale():
    a=owner();a.probe_slot1=torch.zeros(4);a.probe_slot2=torch.zeros(4);z=capture(a,SCOPE)
    r=owner();r.probe_slot1=torch.zeros(4);r.probe_slot2=torch.zeros(4);b=bind(r,z);before=head(r)
    r.probe_slot2=r.probe_slot1;assert head(r)==before
    old=state(r)
    with pytest.raises(ValueError,match='stale receiver head/layout'):restore_into(r,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(r,old)


def test_direct_checkpoint_needs_trusted_layout_and_rejects_alias_tamper():
    a=owner();a.probe_slot1=torch.zeros(4);a.probe_slot2=torch.zeros(4);z=capture(a,SCOPE)
    r=owner();b=bind(r,z);old=state(r)
    with pytest.raises(ValueError,match='source layout receipt'):
        guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=SCOPE,artifact_sha256=z.receipt_sha256,expected_runtime_source_sha256=runtime_source_sha256())
    z.partial['attributes']['probe_slot2']=z.partial['attributes']['probe_slot1']
    assert data_sha256(z.partial)==z.partial_sha256
    with pytest.raises(ValueError,match='full-state/layout receipt'):restore_into(r,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(r,old)


def test_source_version_mismatch_is_refused_before_any_mutation(monkeypatch):
    a=owner();z=capture(a,SCOPE);r=owner();old=state(r);b=bind(r,z)
    with pytest.raises(ValueError,match='source version'):
        guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=SCOPE,artifact_sha256=z.receipt_sha256,expected_runtime_source_sha256='0'*64,source_layout_sha256=guard.tensor_layout_sha256(export_runtime_tree(a)))
    monkeypatch.setattr(guard,'runtime_source_sha256',lambda:'0'*64)
    with pytest.raises(ValueError,match='source version'):restore_into(r,z,SCOPE,z.receipt_sha256,binding=b)
    unchanged(r,old);assert not b.consumed
