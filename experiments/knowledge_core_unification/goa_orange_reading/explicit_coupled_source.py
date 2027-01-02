"""R36 controlled synthetic explicit law fixture, NOT HKB authority."""
from __future__ import annotations
from dataclasses import dataclass,field
import hashlib,time
import numpy as np
from ..goa_orange_integration.prepared_facet_metric import _validate
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .joint_source_model import FACES

@dataclass(frozen=True)
class CoupledGroup:
    facets:tuple
    permutations:tuple
    def __post_init__(self):
        if type(self.facets)is not tuple or not 2<=len(self.facets)<=FACES or tuple(sorted(set(self.facets)))!=self.facets or any(type(i)is not int or not 0<=i<FACES for i in self.facets):raise ValueError('explicit distinct coupled facets')
        if type(self.permutations)is not tuple or len(self.permutations)!=len(self.facets)or any(type(p)is not tuple or len(p)!=3 or set(p)!={0,1,2}or any(type(v)is not int for v in p)for p in self.permutations)or self.permutations[0]!=(0,1,2):raise ValueError('explicit latent permutation law with identity anchor')

def _groups(groups):
    if type(groups)is not tuple or not groups or any(type(g)is not CoupledGroup for g in groups):raise ValueError('explicit controlled coupling groups')
    f=tuple(i for g in groups for i in g.facets)
    if len(set(f))!=len(f):raise ValueError('disjoint controlled coupling groups')
    return groups
def groups_with_singletons(groups):
    used={i for g in groups for i in g.facets}
    return tuple((g.facets,g.permutations)for g in groups)+tuple(((j,),((0,1,2),))for j in range(FACES)if j not in used)

def _frozen(a):return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
def _sha(*parts):
    h=hashlib.sha256()
    for b in parts:
        if type(b)is not bytes:raise ValueError('explicit hash input')
        h.update(len(b).to_bytes(8,'big'));h.update(b)
    return h.hexdigest()
def _tuple_rows(a):return tuple(tuple(row.tolist())for row in a)
def _law_payload(groups):return tuple((g.facets,g.permutations)for g in groups)

@dataclass(frozen=True)
class SyntheticLawReceipt:
    source_id:str
    revision:int
    candidate_ids:tuple
    groups:tuple
    source_view:str
    target_view:str
    known:tuple
    available:tuple
    depths:tuple
    packets:tuple
    source_sha:str
    scope_sha:str
    issuer:object=field(repr=False,compare=False)
    issue_full_audit_bytes:int
    issue_known_prefix_bytes:int
    issue_cpu_ms:float
    synthetic_explicit:bool=field(default=True,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class QualifiedSyntheticLaw:
    receipt:SyntheticLawReceipt
    cells:tuple
    known:tuple
    available:tuple
    groups:tuple
    full_audit_bytes:int
    known_prefix_bytes:int
    qualification_cpu_ms:float
    execution_permitted:bool=field(default=False,init=False)

class ExplicitSyntheticCoupledSource:
    """Independent controlled source-law check, separate from proof scoring.

    Full synthetic table is held only by this fixture. Issuance validates
    authored equality law against constructed table exactly; qualification
    rechecks owner/revision/law/source and known prefix. No hidden values
    returned to proof. Full source audit access is explicitly charged.
    """
    def __init__(self,source_id,revision,candidate_ids,groups,points):
        if type(source_id)is not str or not source_id or type(revision)is not int or revision<0 or type(candidate_ids)is not tuple or not 2<=len(candidate_ids)<=128 or any(type(i)is not str or not i for i in candidate_ids)or len(set(candidate_ids))!=len(candidate_ids):raise ValueError('typed synthetic source inventory')
        self.source_id=source_id;self.revision=revision;self.candidate_ids=candidate_ids;self.groups=_groups(groups);p=np.asarray(points,np.float64)
        if p.shape!=(len(candidate_ids),FACES,3):raise ValueError('explicit full synthetic source')
        k,_=_validate(p)
        if not k.all():raise ValueError('fixture full source must be observed')
        self._points=_frozen(p);self._issuer=object();st=time.process_time_ns();self._source_sha=self._verify_law();self.initial_audit_cpu_ms=(time.process_time_ns()-st)/1e6;self.initial_audit_bytes=self._points.nbytes
    def _verify_law(self):
        p=self._points;_groups(self.groups)
        if type(p)is not np.ndarray or p.dtype!=np.float64 or p.flags.writeable or p.shape!=(len(self.candidate_ids),FACES,3):raise ValueError('synthetic source changed')
        known,_=_validate(p)
        if not known.all():raise ValueError('invalid synthetic full source')
        for g in self.groups:
            q=p[:,g.facets[0]]
            for f,perm in zip(g.facets,g.permutations,strict=True):
                if p[:,f].tobytes()!=q[:,list(perm)].tobytes():raise ValueError('declared coupling not exactly verified by controlled source')
        return _sha(repr((self.source_id,self.revision,self.candidate_ids,_law_payload(self.groups),'synthetic_explicit')).encode(),p.tobytes())
    def _observe(self,known,available,depths):
        n=len(self.candidate_ids);k=np.asarray(known);a=np.asarray(available);d=np.asarray(depths)
        if k.shape!=(n,FACES)or k.dtype!=np.bool_ or a.shape!=(n,)or a.dtype!=np.bool_ or d.shape!=(n,FACES)or d.dtype.kind not in 'iu'or (d<0).any()or(d>16).any():raise ValueError('typed observation scope')
        if np.any(k&~a[:,None])or np.any((d>0)&~k):raise ValueError('missing or unavailable facet cannot expose prefix')
        # Only known actual values are used to form source packets.
        p=np.full((n,FACES,3),np.nan);p[k]=self._points[k]
        cells=tuple(triangular_envelope(row,z,engine='vectorized')for row,z in zip(p,d,strict=True));packets=tuple(map(encode_triangle_wire,cells))
        return k,a,d,cells,packets,int(k.sum())*3*8+sum(map(len,packets))
    def _scope(self,source_view,target_view,k,a,d,packets,source_sha):
        if type(source_view)is not str or type(target_view)is not str or not source_view or not target_view or source_view==target_view:raise ValueError('typed directed law scope')
        return _sha(repr((self.source_id,self.revision,self.candidate_ids,_law_payload(self.groups),source_view,target_view)).encode(),k.tobytes(),a.tobytes(),d.astype('<i8').tobytes(),*packets,source_sha.encode())
    def issue(self,known,available,depths,source_view,target_view):
        start=time.process_time_ns();s=self._verify_law()
        if s!=self._source_sha:raise ValueError('controlled source revision changed without new owner')
        k,a,d,cells,packets,kbytes=self._observe(known,available,depths)
        scope=self._scope(source_view,target_view,k,a,d,packets,s)
        r=SyntheticLawReceipt(self.source_id,self.revision,self.candidate_ids,self.groups,source_view,target_view,_tuple_rows(k),tuple(map(bool,a)),_tuple_rows(d),packets,s,scope,self._issuer,self._points.nbytes,kbytes,(time.process_time_ns()-start)/1e6)
        return r,cells
    def qualify(self,receipt,cells):
        start=time.process_time_ns()
        if type(receipt)is not SyntheticLawReceipt or receipt.issuer is not self._issuer or not receipt.synthetic_explicit or receipt.source_id!=self.source_id or receipt.revision!=self.revision or receipt.candidate_ids!=self.candidate_ids or receipt.groups!=self.groups:raise ValueError('foreign or stale controlled law receipt')
        s=self._verify_law()
        if s!=self._source_sha or s!=receipt.source_sha:raise ValueError('controlled source law revision changed')
        k,a,d,expected,packets,kbytes=self._observe(np.asarray(receipt.known),np.asarray(receipt.available),np.asarray(receipt.depths))
        if self._scope(receipt.source_view,receipt.target_view,k,a,d,packets,s)!=receipt.scope_sha or packets!=receipt.packets:raise ValueError('controlled law mask/prefix tampered')
        if type(cells)is not tuple or len(cells)!=len(expected):raise ValueError('explicit current prefix inventory')
        for c,e,w in zip(cells,expected,packets,strict=True):
            if type(c)is not TriangleEnvelope or encode_triangle_wire(c)!=w or any(v.flags.writeable for v in (c.vertices,c.offset,c.scales))or c.vertices.tobytes()!=e.vertices.tobytes()or c.offset.tobytes()!=e.offset.tobytes()or c.scales.tobytes()!=e.scales.tobytes()or c.logical_bits!=e.logical_bits:raise ValueError('current controlled prefix mismatch')
        return QualifiedSyntheticLaw(receipt,cells,receipt.known,receipt.available,self.groups,self._points.nbytes,kbytes,(time.process_time_ns()-start)/1e6)
    def audit_known(self,receipt):
        """Independent oracle input ONLY observed known values."""
        if type(receipt)is not SyntheticLawReceipt:raise ValueError('typed controlled oracle receipt')
        # Independent audit must not expose any point after mask/prefix
        # tamper, even though the fixture is synthetic.
        q=self.qualify(receipt,tuple(decode_triangle_wire(w,engine='vectorized')for w in receipt.packets))
        k=np.asarray(q.known);p=np.full(self._points.shape,np.nan);p[k]=self._points[k]
        return p
    def audit_full(self):
        """Independent synthetic truth audit only, never witness scoring."""
        return self._points.copy()
