import numpy as np
from tools.probes.deep_research.native_variable_role_span import fit_variable_span,locate_variable_span,SpanSource,support_span
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_context_guard import ContextGuard

def test_variable_spans_order_support_and_ambiguity():
    T=np.eye(64,dtype=np.float32);seq=lambda v:T[[0,1,*v,2]]
    f=[seq([3]),seq([4,5]),seq([6,7,8])]
    model=fit_variable_span([f])
    guard=ContextGuard((_fingerprints(T[[0]])[0],),3,3)
    v=seq([9,10]);span,r=locate_variable_span(v,model,guard);assert span==(2,4)
    active=[SpanSource("key",_fingerprints(T[[9,10]]),"a"*64)]
    assert support_span(v,span,r["status"],active)["status"]=="supported"
    w=seq([10,9]);s,q=locate_variable_span(w,model,guard)
    assert support_span(w,s,q["status"],active)["status"]=="unobserved"
    both=T[[0,1,9,10,2,0,1,4,5,2]]
    assert locate_variable_span(both,model,guard)[1]["status"]=="ambiguous"
    assert locate_variable_span(T[[11,1,9,10,2]],model,guard)[1]["status"]=="context_declined"
