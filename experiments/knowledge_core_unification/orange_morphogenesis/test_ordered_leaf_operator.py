from .ordered_leaf_operator import OrderedLeafOperator

def test_opaque_suffix_rule_and_held_refusal():
    f=[((i,7),(i,8))for i in range(10,18)];c=[((i,7),(i,8))for i in range(20,25)];p=[((i,7),(i,8))for i in range(30,35)]
    r=OrderedLeafOperator(f,c,p);assert r.predict((50,7))==(50,8);assert r.predict((7,)) is None;assert r.predict((50,9)) is None
    b=OrderedLeafOperator(f,c,[(x,x)for x,y in p]);assert b.predict((50,7)) is None;assert b.predict((50,7),audit_raw=True)==(50,8)
