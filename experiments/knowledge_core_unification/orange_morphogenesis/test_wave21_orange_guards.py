from dataclasses import replace
import pytest
from .test_source_role_readback_bank import fixture
from .source_role_readback_bank import SourceRoleReadbackBank
from .context_role_revision import ContextRoleRevision
from .factor_episode_composition import pin
from .test_qualified_frame_session import setup
from .source_maintenance_session import SourceMaintenanceSession

class AlwaysEqual:
    def __eq__(self,other): return True

def test_detached_plan_verification_refuses_malformed_and_spoofed_receipts():
    rows,skills=fixture()
    bank=SourceRoleReadbackBank(rows,skills,owner='owner',source_sha=pin('observations'))
    ctx=ContextRoleRevision.initial(bank,pin('initial'))
    q=(0,0,0,0,0)
    p=bank.plan(q,owner=bank.owner,generation=bank.generation)
    r=ctx.plan(q,owner=bank.owner,generation=ctx.generation)
    assert bank.verify(p) and ctx.verify(r)
    for old in (p,r):
        check=bank.verify if old is p else ctx.verify
        assert not check(replace(old,query=None))
        assert not check(replace(old,query=(False,*old.query[1:])))
        assert not check(replace(old,roles=(AlwaysEqual(),old.roles[1])))
        assert not check(replace(old,supports=((AlwaysEqual(),*old.supports[0][1:]),old.supports[1])))
    assert not ctx.verify(replace(r,codes=(False,r.codes[1])))
    assert not ctx.verify(replace(r,source=AlwaysEqual()))

def test_direct_session_owner_requires_exact_string(tmp_path):
    enc,table,blobs=setup(tmp_path)
    session=SourceMaintenanceSession(enc,table,blobs(((0,1),)))
    with pytest.raises(ValueError):
        session.decode_active_batch((0,),expected_epoch=0,expected_owner=AlwaysEqual())
    assert session.decode_active(0,expected_epoch=0,expected_owner=session.state.owner).token_ids==(0,1)
