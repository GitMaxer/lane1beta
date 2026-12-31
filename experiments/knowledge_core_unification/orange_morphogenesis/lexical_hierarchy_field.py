"""M329 native lexical cue -> mixed observed hierarchical geometry.
All qualifying observed senses retained, no oracle sense selection. This is
an inferred semantic similarity field, never an asserted factual result or
execution permission. Partial hierarchy is explicit; caller may refuse it.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .lexical_path_authority import LexicalPathAuthority
from .hierarchical_source_field import HierarchicalSourceField
from .knowledge_numeric_primitives import frozen

@dataclass(frozen=True,eq=False)
class LexicalHierarchyReceipt:
    lexical_pin:object
    path_pin:str
    lexical:object
    hierarchy:tuple
    width:int
    mode:str
    partial:bool
    field:np.ndarray
    self_field:np.ndarray
    field_pin:str
    inferred:bool=True
    execution_permitted:bool=False

class LexicalHierarchyField:
    def __init__(self,authority,*,incremental_degree=False):
        if type(authority)is not LexicalPathAuthority:raise ValueError('current lexical graph authority')
        self.authority=authority;self.hierarchy=HierarchicalSourceField(authority.paths,one_hop_limit=256,incremental_degree=incremental_degree)
    def read(self,cue,context,*,expected_lexical,expected_paths,width=256,mode='multi',sense_limit=8,allow_partial=True):
        if type(sense_limit)is not int or not 1<=sense_limit<=8 or type(allow_partial)is not bool:raise ValueError('bounded sense policy')
        a=self.authority
        if not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
        q=a.lexical.query(cue,context,expected_pin=expected_lexical)
        if q is None or q.membership_receipt is None or not 1<=len(q.hypotheses)<=sense_limit:return None
        if a.lexical.requalify(q,cue,context,expected_pin=expected_lexical)!=q:return None
        receipts=[];base=[];partial=False;atlas=a.paths.atlas
        for sid,score,proof in q.hypotheses:
            h=self.hierarchy.read(sid,expected_pin=expected_paths,width=width,mode=mode)
            if h is None:return None
            partial|=bool(h.unresolved);receipts.append(h);x=atlas.key_rows(atlas.index[sid],0,width).astype(np.float64);base.append(x/max(1e-12,float(np.linalg.norm(x))))
        if partial and not allow_partial:return None
        def norm(v):
            v=np.mean(np.stack(v),axis=0);n=float(np.linalg.norm(v));return frozen(v/max(n,1e-12))
        field=norm([h.field for h in receipts]);self_field=norm(base);fp=sha256(np.asarray(field,dtype='<f8').tobytes()+np.asarray(self_field,dtype='<f8').tobytes()).hexdigest()
        if not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
        return LexicalHierarchyReceipt(expected_lexical,expected_paths,q,tuple(receipts),width,mode,partial,field,self_field,fp)
    def verify(self,z,cue,context,*,expected_lexical,expected_paths,sense_limit=8,allow_partial=True):
        if type(z)is not LexicalHierarchyReceipt or not z.inferred or z.execution_permitted or z.lexical_pin!=expected_lexical or z.path_pin!=expected_paths:return False
        x=self.read(cue,context,expected_lexical=expected_lexical,expected_paths=expected_paths,width=z.width,mode=z.mode,sense_limit=sense_limit,allow_partial=allow_partial)
        if x is None or x.lexical!=z.lexical or x.partial!=z.partial or x.field_pin!=z.field_pin or not np.array_equal(x.field,z.field) or not np.array_equal(x.self_field,z.self_field) or type(z.hierarchy)is not tuple or len(x.hierarchy)!=len(z.hierarchy):return False
        # Aggregate equality alone is insufficient: preserve every independently
        # qualified source receipt in the same observed lexical sense order.
        for a,b in zip(x.hierarchy,z.hierarchy):
            if type(b)is not type(a) or (a.owner_pin,a.root,a.width,a.mode,a.one_hop_limit,a.evidence,a.unresolved,a.field_pin,a.inferred,a.execution_permitted)!=(b.owner_pin,b.root,b.width,b.mode,b.one_hop_limit,b.evidence,b.unresolved,b.field_pin,b.inferred,b.execution_permitted) or not np.array_equal(a.field,b.field):return False
        return True
