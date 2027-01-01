import pytest
from experiments.knowledge_core_unification.yellow.y545.audit import native_order
def test_actual_native_route_order():
 # Shared tonic budget is consumed by the first native executed zone.
 assert native_order({'frame':{'active':[1,0]}},{'local_rows':[{},{}],'branch_rows':[{},{}]})==(1,0)
 assert native_order({'frame':{'active':[1]}},{'local_rows':[None,{}],'branch_rows':[None,{}]})==(1,0)
 with pytest.raises(AssertionError):native_order({'frame':{'active':[1,1]}},{'local_rows':[None,{}],'branch_rows':[None,{}]})
 with pytest.raises(AssertionError):native_order({'frame':{'active':[1]}},{'local_rows':[{},{}],'branch_rows':[None,{}]})
