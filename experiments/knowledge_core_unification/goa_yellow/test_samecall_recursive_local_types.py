"""Private same-current reused recursive admission preserves canonical guards."""
from dataclasses import replace
from .test_recursive_local_types import hc,spoof_fact,spoof_role
from .benchmark_recursive_reasoning import fixture,FULL,S
from .law_catalog import caller_catalog_pin
from .samecall_logical_reuse import orchestrate_reused
from .logical_orchestration import LogicalTask,orchestrate
from .logical_alternatives import read_logical_alternatives
from .shared_logical_alternatives import read_shared_logical_alternatives


def test_private_reused_engine_current_fact_and_relevant_role(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,2)],direction='right',seed=False,extra=(('x1','reach','x5','actual-seed'),))
    p,_=caller_catalog_pin(b,w,laws,owner='owner',context=S);t=LogicalTask(p,laws,q)
    a=orchestrate_reused(b,w,t,budget=100000);z=orchestrate(b,w,t,budget=100000)
    assert a.primary_qualified and z.primary_qualified and a.values==z.values
    n=spoof_fact(h,w,'f0','source','foreign-label');x=orchestrate_reused(b,n,t,budget=100000)
    assert not x.primary_qualified and not x.values and x.primary is None and x.reason=='noncanonical_actual_fact_type'
    # Relevant terminal role subclass before any exposed row read; actual
    # canonical stored functionality true, overridden false.
    role=next(r for r in w.roles if r.name=='edge');w=h.Map(w.entities,tuple(replace(r,functional=True) if r is role else r for r in w.roles),w.facts)
    n=spoof_role(h,w,'edge');p,_=caller_catalog_pin(b,n,laws,owner='owner',context=S);t=LogicalTask(p,laws,q)
    x=orchestrate_reused(b,n,t,budget=100000)
    assert not x.primary_qualified and not x.values and x.reason=='noncanonical_actual_role_type'


def test_shared_alternative_independent_current_sources_no_invariant(hc):
    from .test_logical_alternatives import LogicalAlternativesTests
    h,b=hc;f=LogicalAlternativesTests();f.h=h;f.b=b
    w,t,nav=f.make('recursive');a=read_logical_alternatives(b,w,t,nav,budget=100000);z=read_shared_logical_alternatives(b,w,t,nav,budget=100000)
    assert a.every_candidate_qualified and z.every_candidate_qualified and a.invariant_conditional_values==z.invariant_conditional_values==('x',)
    n=spoof_fact(h,w,'f0','source','false-independent-label')
    for fn in (read_logical_alternatives,read_shared_logical_alternatives):
        x=fn(b,n,t,nav,budget=100000)
        assert not x.every_candidate_qualified and not x.invariant_conditional_values
        assert any(z.reason=='noncanonical_actual_fact_type' for z in x.alternatives)
    # Relevant current Role subclass cannot bypass same-call representative
    # candidate admission even if current source values themselves canonical.
    class Spoof(h.Role):
        def __getattribute__(self,name):
            if name=='functional':return True
            return super().__getattribute__(name)
    n=h.Map(w.entities,tuple(Spoof(**vars(r)) if r.name=='head' else r for r in w.roles),w.facts)
    assert n.version==w.version
    x=read_shared_logical_alternatives(b,n,t,nav,budget=100000)
    assert not x.every_candidate_qualified and not x.invariant_conditional_values
