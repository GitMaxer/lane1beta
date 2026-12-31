from .anonymous_edit_catalog import AnonymousEditCatalog

def test_examples_resolve_anonymous_operation_and_conflict():
    p=lambda k:[((i,7),(i,8))for i in range(k,k+4)]+[((i,7),(i,9))for i in range(k+4,k+8)]
    model=AnonymousEditCatalog(p(10),p(20),p(30));assert model.predict((50,7),()).status=='ambiguous';assert model.predict((50,7),(((60,7),(60,8)),((61,7),(61,8)))).output==(50,8)
    assert model.predict((50,7),(((60,7),(60,8)),((61,7),(61,9)))).output is None
