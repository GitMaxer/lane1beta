import pytest
from .qualified_anonymous_edit import qualify,RuleEvidence
from .ordered_leaf_operator import Rule

def test_independent_dedup_and_zero_error_gate():
    r=Rule((7,),(8,),(),0);q=Rule((7,),(9,),(),0)
    f=[RuleEvidence(r,'f'+str(i),True)for i in range(3)]+[RuleEvidence(q,'alias',True)]*20;c=[RuleEvidence(r,'c'+str(i),True)for i in range(3)]+[RuleEvidence(q,'other',True)]*20
    assert qualify(f,c).qualified==frozenset({r})
    assert not qualify(f,c+[RuleEvidence(r,'error',False)]).qualified
    with pytest.raises(ValueError):qualify(f,c+[RuleEvidence(r,'f0',True)])

def test_family_pool_requires_unique_group_support_and_no_errors():
    from .qualified_anonymous_edit import qualify_hierarchical,family
    rules=[Rule((7,),(8,),(i,),0)for i in range(8)]
    f=[RuleEvidence(r,'f'+str(i),True)for i,r in enumerate(rules)];c=[RuleEvidence(r,'c'+str(i),True)for i,r in enumerate(rules)]
    a=qualify_hierarchical(f,c);assert not a.specific.qualified and a.families==frozenset({family(rules[0])})
    assert not qualify_hierarchical(f,c+[RuleEvidence(rules[0],'bad',False)]).families
