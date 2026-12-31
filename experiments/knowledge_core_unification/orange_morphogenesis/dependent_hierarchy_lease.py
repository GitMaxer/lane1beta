"""M349 selective source-current hierarchy field renewal.
Pin all traversed source subjects (including empty/unobserved frontiers)
AND every actual broadness degree used by specific hierarchy geometry.
An unrelated source can change degree without changing any typed path;
that must invalidate the specific field. Multi geometry needs no degree.
"""
from dataclasses import replace
from .dependent_path_lease import _policy,_stamp,_dependencies
from .hierarchical_source_field import HierarchicalSourceField,RELW
def _degree_dependencies(x):
    if x.mode!='specific':return ()
    h=x.evidence[tuple(RELW).index('hypernym')];seen={x.root};out=set()
    for q in (h,)+x.evidence[-2:]:
        ts={p[-1] for p in q.paths}-seen;out|=ts;seen|=ts
    return tuple(sorted(out))
class DependentHierarchyLease:
    __slots__=('_field_owner','_result','_stamps','_degree_stamps','_policy','_limit')
    def __init__(self,field_owner,root,*,expected_pin,width=256,mode='multi'):
        if type(field_owner)is not HierarchicalSourceField:raise ValueError('original hierarchy owner required')
        o=field_owner.owner
        with o._lock:
            x=field_owner.read(root,expected_pin=expected_pin,width=width,mode=mode)
            if x is None or not field_owner.verify(x,expected_pin=expected_pin):raise ValueError('current verified hierarchy required')
            self._field_owner=field_owner;self._result=x;self._policy=_policy(o);self._limit=field_owner.one_hop_limit
            deps={s for q in x.evidence for s in _dependencies(q,self._limit if len(q.roles)==1 else 64)}
            self._stamps=tuple((s,_stamp(o,s)) for s in sorted(deps))
            deg=o._current_hypernym_degree() if mode=='specific' else {};self._degree_stamps=tuple((s,deg[s]) for s in _degree_dependencies(x))
    @property
    def dependencies(self):return tuple(s for s,_ in self._stamps)
    @property
    def degree_dependencies(self):return tuple(s for s,_ in self._degree_stamps)
    def read(self,*,expected_pin):
        f=self._field_owner;o=f.owner
        with o._lock:
            if expected_pin!=o.pin() or _policy(o)!=self._policy or f.one_hop_limit!=self._limit:return None
            if any(_stamp(o,s)!=p for s,p in self._stamps):return None
            if self._degree_stamps:
                deg=o._current_hypernym_degree()
                if any(deg[s]!=d for s,d in self._degree_stamps):return None
            x=self._result
            return replace(x,owner_pin=expected_pin,evidence=tuple(replace(q,owner_pin=expected_pin) for q in x.evidence))
