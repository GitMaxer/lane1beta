"""Guard planning unit controls; actual HKB oracle is a separate benchmark."""
from dataclasses import dataclass

from .extraction import ExtractionBudget
from .guard_plan import guarded_reason_hkb
from .proofs import Query
from .test_extraction import Fact, FixtureMap, Role


@dataclass(frozen=True)
class Law:
    key: str
    path: tuple[str,...]
    head: str
    guard: tuple[str,str] | None = None
    sources: tuple[str,...] = ()
    fit_versions: tuple[tuple[str,str],...] = ()


class TypedFixture(FixtureMap):
    """Lookup-only test double, not HKB Ultimate implementation or evidence."""
    def check(self, law, subject):
        head=self.schema[law.head];kind=self.entities[subject]
        if head.domain!=kind:raise ValueError('head domain')
        if law.guard:
            r=self.schema[law.guard[0]]
            if not r.functional or r.domain!=kind or r.target!=self.entities[law.guard[1]]:
                raise ValueError('guard type')
        for p in law.path:
            r=self.schema[p]
            if r.domain!=kind:raise ValueError('path type')
            kind=r.target
        if kind!=head.target:raise ValueError('head target')


def fixture(guard='yes',heavy=1,stale=False):
    entities={'a':'A','b':'B','c':'C','d':'D','n':'N','m':'M','other':'D','yes':'Flag','no':'Flag'}
    roles=(Role('h','A','D'),Role('p','A','B'),Role('q','B','C'),Role('u','C','D'),
           Role('g','A','Flag'),Role('v','A','N'),Role('w','N','M'),Role('x','M','D'))
    triples=[('a','p','b'),('b','q','c'),('c','u','d'),('a','v','n'),('n','w','m'),('m','x','other')]
    if guard=='conflict':triples.extend((('a','g','yes'),('a','g','no')))
    elif guard is not None:triples.extend((('a','g',guard),)*heavy)
    facts=tuple(Fact(f'r{i:03d}','ctx',a,p,b,f's{i}') for i,(a,p,b) in enumerate(triples))
    laws=(Law('active',('p','q','u'),'h',('g','yes')),
          Law('inactive',('v','w','x'),'h',('g','no'),fit_versions=(('ctx','wrong'),) if stale else ()))
    return TypedFixture(entities,roles,facts),laws


def run(world,laws,budget=4096,**kwargs):
    e=ExtractionBudget(max_rows=1024,max_edges=1024,max_lookups=256)
    return guarded_reason_hkb(world,Query('a','h'),laws,owner='owner',context='ctx',
                              budget=budget,extraction_budget=e,verification_budget=e,
                              extraction_fraction=.4,**kwargs)


def test_verified_false_guard_never_queries_inactive_body():
    world,laws=fixture()
    r=run(world,laws)
    assert r.status=='derived' and r.reason.reason.final.witnesses[0].object=='d'
    assert r.excluded_laws==('inactive',) and not r.missing_guards
    assert set(r.selected_roles)=={'h','g','p','q','u'}
    assert not any(p in ('v','w','x') for _,_,p in world.calls)
    assert not r.execution_permitted


def test_missing_guard_is_unknown_not_false_and_no_path_read():
    world,laws=fixture(None)
    r=run(world,laws)
    assert r.status=='unknown' and not r.excluded_laws
    assert set(r.missing_guards)=={'active','inactive'}
    assert set(r.selected_roles)=={'h','g'}
    assert {p for _,_,p in world.calls}<= {'h','g'}


def test_conflicting_guard_refuses_and_stale_inactive_law_precedes_pruning():
    world,laws=fixture('conflict')
    r=run(world,laws,cache_guard_value=True)
    assert r.status=='refused' and set(r.guard_conflicts)=={'active','inactive'}
    assert {p for _,_,p in world.calls}<= {'h','g'}
    world,laws=fixture(stale=True)
    r=run(world,laws,retry_fraction=.35)
    assert r.status=='refused_stale_law' and r.reason is None and not world.calls
    assert r.preflight_extraction_work==r.main_extraction_work==0


def test_heavy_guard_retry_requires_verified_whole_slot_and_independent_knobs():
    world,laws=fixture(heavy=17)
    r=run(world,laws,retry_fraction=.35,cache_guard_value=True)
    assert r.status=='derived' and r.retry_status=='extended_verified'
    assert r.preflight_retry_work>0 and r.excluded_laws==('inactive',)
    assert not any(p in ('v','w','x') for _,_,p in world.calls)
    plain=run(*fixture(heavy=17),retry_fraction=0.,cache_guard_value=False)
    assert plain.retry_status=='not_requested' and plain.status=='derived'
    # With only one tiny inactive branch the extra verified retry can cost
    # more than scanning it; this negative control must remain visible.
    assert r.work>plain.work
    cache_only=run(*fixture(),retry_fraction=0.,cache_guard_value=True)
    retry_only=run(*fixture(),retry_fraction=.35,cache_guard_value=False)
    assert cache_only.cache_guard_value and not retry_only.cache_guard_value
    assert cache_only.status==retry_only.status=='derived'


def test_budget_lattice_never_uses_unverified_partial_guard_for_wrong_answer():
    world,laws=fixture(heavy=17)
    for cap in range(0,512,7):
        r=run(world,laws,budget=cap,retry_fraction=.35,cache_guard_value=True)
        assert r.work<=cap and not r.execution_permitted
        if r.status=='derived':
            assert r.reason.reason.final.witnesses[0].object=='d'
        if r.excluded_laws:
            assert r.preflight_status in ('verified','selection_partial')
            assert r.excluded_laws==('inactive',)
