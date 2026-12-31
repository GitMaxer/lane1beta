"""M388 optional detached cumulative FIT repair tombstones.
A separate trusted receipt binds lineage to the chart generation, not a
second live owner. Start only from complete FIT content history before any
withdrawal; then certify exactly one known FIT withdrawal and repair.
No in-place publication. Persist the lineage pin externally with the new
chart generation; losing it must not be interpreted as clean history.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .independent_projection_charts import IndependentProjectionCharts
from .projection_chart_repair import prepare_repair
from .observed_projection_basis import ObservedProjectionBasis
from .corpus_context_bank import ContextBank
from .typed_source_journal import canonical

@dataclass(frozen=True)
class RepairLineage:
    charts_pin:str
    charts:tuple
    retired_sources:tuple
    retired_content:tuple
    previous:str
    generation:int
    pin:str

def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def _body(pin,charts,ids,content,previous,counter):
    return dict(schema='orange.chart-repair-lineage.v1',charts_pin=pin,charts=[list(x)for x in charts],retired_sources=list(ids),retired_content=list(content),previous=previous,generation=counter)
def _create(pin,rows,ids,content,previous,counter):
    ids=tuple(sorted(ids));content=tuple(sorted(content))
    h=sha256(canonical(_body(pin,rows,ids,content,previous,counter))).hexdigest()
    return RepairLineage(pin,rows,ids,content,previous,counter,h)
def _verify(lineage,expected):
    if type(lineage)is not RepairLineage or not _hex(expected)or expected!=lineage.pin or not _hex(lineage.charts_pin)or type(lineage.generation)is not int or lineage.generation<0 or type(lineage.charts)is not tuple or type(lineage.retired_sources)is not tuple or type(lineage.retired_content)is not tuple or (lineage.generation==0 and lineage.previous!='')or (lineage.generation>0 and not _hex(lineage.previous)):
        raise ValueError('trusted current repair lineage required')
    if not lineage.charts or any(type(x)is not tuple or len(x)!=3 or type(x[0])is not str or not x[0]or not _hex(x[1])or not _hex(x[2]) for x in lineage.charts) or tuple(sorted(lineage.charts))!=lineage.charts or len({x[0]for x in lineage.charts})!=len(lineage.charts):raise ValueError('canonical lineage chart inventory')
    if sha256(repr(lineage.charts).encode()).hexdigest()!=lineage.charts_pin:raise ValueError('lineage chart owner differs')
    if len(lineage.retired_sources)!=lineage.generation or len(lineage.retired_content)!=lineage.generation or any(type(x)is not str or not x for x in lineage.retired_sources)or any(not _hex(x)for x in lineage.retired_content)or len(set(lineage.retired_sources))!=lineage.generation or len(set(lineage.retired_content))!=lineage.generation:raise ValueError('canonical retired inventory')
    if lineage!=_create(lineage.charts_pin,lineage.charts,lineage.retired_sources,lineage.retired_content,lineage.previous,lineage.generation):raise ValueError('canonical lineage receipt differs')
def export_lineage(lineage,*,expected_lineage):
    """Canonical history bytes, separate from the chart/owner archive."""
    _verify(lineage,expected_lineage)
    raw=canonical(_body(lineage.charts_pin,lineage.charts,lineage.retired_sources,lineage.retired_content,lineage.previous,lineage.generation))
    if len(raw)>16*1024*1024:raise ValueError('bounded repair lineage')
    return raw

def restore_lineage(raw,*,expected_lineage,expected_charts):
    if type(raw)is not bytes or not 1<=len(raw)<=16*1024*1024 or not _hex(expected_lineage)or sha256(raw).hexdigest()!=expected_lineage or not _hex(expected_charts):raise ValueError('trusted current lineage bytes')
    try:d=json.loads(raw)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid repair lineage')from e
    keys={'schema','charts_pin','charts','retired_sources','retired_content','previous','generation'}
    if type(d)is not dict or set(d)!=keys or canonical(d)!=raw or d['schema']!='orange.chart-repair-lineage.v1' or d['charts_pin']!=expected_charts or type(d['charts'])is not list or any(type(x)is not list for x in d['charts'])or type(d['retired_sources'])is not list or type(d['retired_content'])is not list:raise ValueError('canonical current repair lineage')
    value=RepairLineage(d['charts_pin'],tuple(tuple(x)for x in d['charts']),tuple(d['retired_sources']),tuple(d['retired_content']),d['previous'],d['generation'],expected_lineage)
    _verify(value,expected_lineage)
    return value

def _rows(charts,*,require_active=True):
    rows=[]
    for name,basis,bank in charts._charts:
        cp=getattr(basis,'_source_content',None)
        if cp is None or set(cp)!=set(basis._sources)or len(set(cp.values()))!=len(cp)or any(not _hex(p)for p in cp.values()):raise ValueError('complete independent FIT content required')
        if require_active and (basis._blocked or basis._retired):raise ValueError('active FIT chart required')
        rows.append((name,basis.pin(),bank.pin()))
    return tuple(rows)
def begin(charts,*,expected_charts):
    if type(charts)is not IndependentProjectionCharts:raise ValueError('current chart collection')
    with charts._locked():
        if charts._pin()!=expected_charts:raise ValueError('current chart generation required')
        charts._validate()
        return _create(expected_charts,_rows(charts),(),(),'',0)
def repair(current,name,new_basis,new_bank,*,expected_current,lineage,expected_lineage,expected_retained,expected_new):
    """Return a staged collection and a successor receipt; original stays blocked."""
    _verify(lineage,expected_lineage)
    if type(current)is not IndependentProjectionCharts or type(name)is not str or type(new_basis)is not ObservedProjectionBasis or type(new_bank)is not ContextBank or type(expected_retained)is not dict or type(expected_new)is not dict:raise ValueError('current chart collection and explicit staged repair')
    # Capture intended staged owner separately, without lock inversion.
    with new_basis._lock,new_bank._lock:
        staged=(new_basis.pin(),new_bank.pin())
    with current._locked():
        if current._pin()!=expected_current:raise ValueError('current chart generation required')
        current._validate();rows=dict((n,(bp,mp))for n,bp,mp in _rows(current,require_active=False));previous=dict((n,(bp,mp))for n,bp,mp in lineage.charts)
        if set(rows)!=set(previous)or name not in rows or any(rows[n]!=previous[n]for n in rows if n!=name):raise ValueError('unrelated chart changed since lineage receipt')
        _,old,bank=next(x for x in current._charts if x[0]==name)
        if not old._blocked or old._generation!=1 or len(old._retired)!=1 or bank.pin()!=previous[name][1]:raise ValueError('exactly one FIT withdrawal since prior generation')
        # Existing basis ownership digest encodes geometry, generation and
        # retirement. Reconstruct the prior active owner without mutating it.
        old_active=sha256(repr((old._geometry,0,(),False)).encode()).hexdigest()
        if old_active!=previous[name][0]:raise ValueError('withdrawn chart is not successor of prior active owner')
        source=next(iter(old._retired));content=old._source_content[source]
        ids=set(lineage.retired_sources)|{source};pins=set(lineage.retired_content)|{content}
        new_content=getattr(new_basis,'_source_content',None)
        if new_content is None or set(new_content)!=set(new_basis._sources)or set(new_basis._sources)&ids or set(new_content.values())&pins:raise ValueError('historically retired source or content')
        before=current._pin()
        expected_rows=tuple((n,*(staged if n==name else rows[n])) for n in sorted(rows))
    out=prepare_repair(current,name,new_basis,new_bank,expected_current=before,expected_retained=expected_retained,expected_new=expected_new)
    with out._locked():
        result_rows=_rows(out);pin=out._pin()
        # Shared neighboring owners can mutate after prepare_repair returns.
        # A successor may certify only the exact intended single-chart change.
        if result_rows!=expected_rows:raise ValueError('repair owners changed before lineage certification')
        if any(set(b._sources)&ids or set(b._source_content.values())&pins for _,b,_ in out._charts):raise ValueError('historically retired source or content in resulting collection')
        successor=_create(pin,result_rows,ids,pins,lineage.pin,lineage.generation+1)
    return out,successor
