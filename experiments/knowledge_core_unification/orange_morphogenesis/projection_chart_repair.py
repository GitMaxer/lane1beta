"""M384 detached selective re-fit of withdrawn FIT chart.
The old collection remains a blocked owner; no implicit pointer publication.
Caller supplies independently verified current retained and new FIT pins.
Shared ExperienceCore remains authoritative in integration.
"""
from .independent_projection_charts import IndependentProjectionCharts
from .observed_projection_basis import ObservedProjectionBasis
from .corpus_context_bank import ContextBank
from .knowledge_numeric_primitives import digest_array
def _packets(p):return {s:x.pin for s,x in p.items()}
def _same_reference(a,b):
    return (digest_array(a._keys)==digest_array(b._keys) and digest_array(a._prior)==digest_array(b._prior) and
            _packets(a._fit)==_packets(b._fit) and _packets(a._support)==_packets(b._support) and
            a._retired==b._retired and a._generation==b._generation and a._blocked==b._blocked and
            (a.n,a._radius,a._exponent,a._shift,a._cos,a._margin,a._min_sources)==(b.n,b._radius,b._exponent,b._shift,b._cos,b._margin,b._min_sources))
def prepare_repair(current,name,new_basis,new_bank,*,expected_current,expected_retained,expected_new):
    if type(current)is not IndependentProjectionCharts or type(name)is not str or type(new_basis)is not ObservedProjectionBasis or type(new_bank)is not ContextBank or type(expected_retained)is not dict or type(expected_new)is not dict:raise ValueError('detached explicit chart repair')
    # New owners must be privately staged. No publication or shared mutable
    # state is changed here. Old unrelated references are intentionally reused.
    with current._locked():
        if current._pin()!=expected_current:raise ValueError('current chart generation required')
        old=next((x for x in current._charts if x[0]==name),None)
        if old is None:raise ValueError('known chart identity')
        _,ob,om=old
        if not ob._blocked or not ob._retired or om._blocked or new_basis is ob or new_bank is om:raise ValueError('only withdrawn unblocked-support chart may be repaired')
        if any(new_basis is x[1]or new_bank is x[2]for x in current._charts):raise ValueError('fresh private staged owner')
        retained={s:p for s,p in ob._sources.items()if s not in ob._retired}
        if retained!=expected_retained or set(expected_new)&(set(ob._sources)|set(ob._retired))or set(retained)&set(expected_new):raise ValueError('independent exact retained/new FIT history')
        # Caller owns both staged objects exclusively until publication.
        with new_basis._lock,new_bank._lock:
            if new_basis._blocked or new_basis._generation!=0 or new_basis._retired or new_basis._sources!=retained|expected_new or new_basis.policy!=ob.policy or new_basis._prior_pin!=ob._prior_pin or not _same_reference(om,new_bank):raise ValueError('repair changed unrelated dependencies or policy')
            # A different source name cannot reintroduce a retired FIT document.
            # Legacy v1 cold snapshots lack this content history: no new FIT
            # identity is admitted until original packets requalify the archive.
            old_content=getattr(ob,'_source_content',None);new_content=getattr(new_basis,'_source_content',None)
            if old_content is None:
                if expected_new:raise ValueError('new FIT repair requires original content history')
            else:
                if new_content is None or set(new_content)!=set(new_basis._sources)or set(old_content)!=set(ob._sources):raise ValueError('complete FIT repair content history')
                if any(old_content[s]!=new_content[s]for s in retained):raise ValueError('retained FIT content differs')
                if {new_content[s]for s in expected_new}&set(old_content.values()):raise ValueError('retired or retained FIT content may not reenter under new identity')
            rows=[(n,new_basis,new_bank)if n==name else (n,b,m)for n,b,m in current._charts]
            # Avoid lock order inversion by releasing current before constructing
            # the result. Re-check after staging and ensure shared refs unchanged.
            staged_pin=(new_basis.pin(),new_bank.pin())
    out=IndependentProjectionCharts(rows)
    with current._locked():
        if current._pin()!=expected_current:raise ValueError('repair base became stale during staging')
        with new_basis._lock,new_bank._lock:
            if (new_basis.pin(),new_bank.pin())!=staged_pin:raise ValueError('repair stage changed before publication')
    return out
