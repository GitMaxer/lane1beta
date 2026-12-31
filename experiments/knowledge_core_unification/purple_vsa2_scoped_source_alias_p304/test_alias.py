from .alias import Memory,Observation,coordinate
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import make_plan
from hashlib import sha256
import numpy as np,pytest
def test_scoped_conflict_and_independent_revisions():
 m=Memory();a=Observation("a"*64,"plain","temperature","low","cold");b=Observation("b"*64,"plain","moisture","low","dry");n=m.revise((a,b),expected=m.sha);assert n.resolve("plain","temperature","low")=="cold" and n.resolve("plain","moisture","low")=="dry";assert n.resolve("reported","temperature","low") is None
 c=Observation("c"*64,"plain","temperature","low","warm");o=n.revise((c,),expected=n.sha);assert o.resolve("plain","temperature","low") is None and o.resolve("plain","moisture","low")=="dry"
 with pytest.raises(ValueError):n.revise((c,),expected=m.sha)
