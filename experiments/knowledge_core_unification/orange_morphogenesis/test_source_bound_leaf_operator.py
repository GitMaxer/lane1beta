from dataclasses import replace
import pytest
from .source_bound_leaf_operator import LeafObservation,SourceBoundLeafOperator

def rows():
    return [LeafObservation(f'{role}-{split}-{i}',f'{role}-lemma-{i}','a'*64,role,split,(i,7),(i,target))for role,target in [('plural',8),('past',9)]for split,offset in [('fit',10),('cal',20),('protected',30)]for i in range(offset,offset+4)]

def test_selective_withdraw_and_alias():
    rr=rows();o=SourceBoundLeafOperator(rr);p=o.receipt('plural',(50,7),expected_owner=o.owner,expected_generation=o.generation('plural'));q=o.receipt('past',(50,7),expected_owner=o.owner,expected_generation=o.generation('past'));assert p and q and p.output==(50,8)and q.output==(50,9)
    r=rr[4];gen=o.withdraw(r.source,expected_owner=o.owner,expected_source_pin=r.pin,expected_generation=p.generation);assert gen!=p.generation and not o.verify(p,(50,7),expected_owner=o.owner)and o.verify(q,(50,7),expected_owner=o.owner)
    assert o.receipt('past',(50,7),expected_owner=o.owner,expected_generation=q.generation)==q
    with pytest.raises(ValueError):o.withdraw(r.source,expected_owner=o.owner,expected_source_pin=r.pin,expected_generation=gen)
    with pytest.raises(ValueError):SourceBoundLeafOperator(rr+[replace(rr[0],source='alias',group='new')])
    assert not o.verify(replace(q,output=(50,99)),(50,7),expected_owner=o.owner)
