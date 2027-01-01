from dataclasses import replace
import pytest
from .test_source_role_readback_bank import fixture
from .source_role_readback_bank import SourceRoleReadbackBank
from .factor_episode_composition import pin
from .context_role_revision import ContextRoleRevision
def test_context_revision_independent_frozen_bank_and_reversion():
    rows,skills=fixture()
    bank=SourceRoleReadbackBank(rows,skills,owner='owner',source_sha=pin('observations'))
    a=ContextRoleRevision.initial(bank,pin('source0'))
    changed=tuple(replace(r,labels=((r.labels[0]+1)%3,r.labels[1]))if r.visible[4]==1 else r for r in rows)
    b=a.revise(changed,source=pin('source1'),expected_generation=a.generation)
    c=b.revise(rows,source=pin('source2'),expected_generation=b.generation)
    q=(2,0,1,1,1);p=a.plan(q,owner=bank.owner,generation=a.generation)
    p1=b.plan(q,owner=bank.owner,generation=b.generation)
    p2=c.plan(q,owner=bank.owner,generation=c.generation)
    assert p.codes[0]!=p1.codes[0] and p.codes[1]==p1.codes[1]
    assert p.roles[0]!=p1.roles[0] and p.roles[1]==p1.roles[1] and p.roles==p2.roles
    assert not c.verify(p) and c.verify(p2)
    protected=(0,0,0,0,0);old=a.plan(protected,owner=bank.owner,generation=a.generation)
    assert b.verify(b.rebind(old,old=a))
    with pytest.raises(ValueError):b.rebind(p,old=a)
    with pytest.raises(ValueError):a.revise(changed,source=pin('source1'),expected_generation='stale')
    bad=list(rows);bad[0]=replace(bad[0],labels=((bad[0].labels[0]+1)%3,bad[0].labels[1]))
    with pytest.raises(ValueError):a.revise(bad,source=pin('bad'),expected_generation=a.generation)
