from itertools import product
from dataclasses import replace
import pytest
from .source_role_readback_bank import SourceExample,AcquiredRole,SourceRoleReadbackBank
from .factor_episode_composition import pin
def fixture():
    rows=tuple(SourceExample(v,((v[0]+2*v[1]+2*v[4])%3,(2*v[2]+v[3]+2*v[4])%3),str(i))for i,v in enumerate(product(range(3),repeat=5)))
    skills=[]
    for role,code in product(range(2),range(3)):
        for ctx in (0,1):
            r=next(r for r in rows if r.labels[role]==code and r.visible[4]==ctx)
            name=f'{role}:{code}:{ctx}'
            skills.append(AcquiredRole(role,code,name,r.identity,r.visible,pin(name)))
    return rows,tuple(skills)
def test_role_bank_requires_distinct_source_contexts_and_exact_lease():
    rows,skills=fixture();owner='owner';source=pin('source');bank=SourceRoleReadbackBank(rows,skills,owner=owner,source_sha=source)
    q=(2,0,1,1,0);p=bank.plan(q,owner=owner,generation=bank.generation)
    assert p is not None and bank.verify(p) and len(p.roles)==2 and not p.execution_permitted
    assert all(len(s)==2 for s in p.supports)
    affected=next(r for r in skills if r.prompt_id==p.supports[0][1])
    revised=SourceRoleReadbackBank(rows,tuple(r for r in skills if r!=affected),owner=owner,source_sha=source)
    assert not revised.verify(p)
    assert revised.plan(q,owner=owner,generation=revised.generation) is None
    with pytest.raises(ValueError):bank.plan(q,owner='other',generation=bank.generation)
    with pytest.raises(ValueError):SourceRoleReadbackBank(rows,skills+(skills[0],),owner=owner,source_sha=source)
    with pytest.raises(ValueError):SourceRoleReadbackBank(rows,tuple(replace(r,code=(r.code+1)%3)if r==skills[0]else r for r in skills),owner=owner,source_sha=source)
    with pytest.raises(AttributeError):del bank.acquired
