from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
from .union_current_contrastive import union_rank_current_contrastive

def test_exact_union_cold_and_alias_fallback():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,)).proof
    q=tuple(ContrastiveRankRequest(z,y[:4])for z in x[:3])
    old=batch_rank_current_contrastive(b,proof=m,requests=q);new=union_rank_current_contrastive(b,proof=m,requests=q)
    assert new.batch==old and new.engine=='union' and new.batch.source_calls==79
    assert union_rank_current_contrastive(KnowledgeBody.loads(raw),proof=m,requests=q)==new and b.dumps()==raw
    alias=replace(y[0],packet=b' '+y[0].packet)
    v=(q[0],ContrastiveRankRequest(x[1],(alias,*y[1:4])))
    # Canonical aliases either exact legacy validation/acceptance or refusal,
    # never merge arbitrary raw differing expectations in the union path.
    expected=batch_rank_current_contrastive(b,proof=m,requests=v)
    assert union_rank_current_contrastive(b,proof=m,requests=v).batch==expected and union_rank_current_contrastive(b,proof=m,requests=v).engine=='exact_legacy_fallback'
    with pytest.raises(ValueError):union_rank_current_contrastive(b,proof=m,requests=(ContrastiveRankRequest(x[0],(y[0],y[0])),))

def test_union_residual_multiple_groups_exact():
    b,s,F,C,x,y,p=fixture(groups=13)
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    residual=C[12:];q=tuple(ContrastiveRankRequest(p.left,tuple(z.right for z in residual if z.group==p.group))for p in residual)
    q=(*q,ContrastiveRankRequest(x[0],y[:4]))
    old=batch_rank_current_contrastive(b,proof=m,requests=q);new=union_rank_current_contrastive(b,proof=m,requests=q)
    assert new.batch==old and new.batch.source_calls==93

def test_same_canonical_packet_across_distinct_logical_scopes_counts_twice():
    b,s,F,C,x,y,p=fixture()
    # Two distinct chart keys with same actual scope/context/packet inventory.
    left=s[0];right=replace(left,key='same-source-second-role-chart')
    F=tuple(replace(z,right=z.left) for z in F);C=tuple(replace(z,right=z.left)for z in C)
    model=fit_current_contrastive(b,namespace=b._owner.namespace,specs=(left,right),fit=F,select=C,mode='cross_diagonal',regs=(.01,)).proof
    q=tuple(ContrastiveRankRequest(z,x[:4])for z in x[:3])
    old=batch_rank_current_contrastive(b,proof=model,requests=q);new=union_rank_current_contrastive(b,proof=model,requests=q)
    assert new.batch==old and old.source_calls==40
    assert all(r.source_calls==41 for r in old.rankings)
