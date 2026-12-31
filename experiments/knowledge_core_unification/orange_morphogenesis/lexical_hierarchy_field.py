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
from .prepared_experience_chart import frozen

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
    def __init__(self,authority):
        if type(authority)is not LexicalPathAuthority:raise ValueError('current lexical graph authority')
        self.authority=authority;self.hierarchy=HierarchicalSourceField(authority.paths,one_hop_limit=256)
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
            partial|=bool(h.unresolved);receipts.append(h);x=atlas._keys[atlas.index[sid],:width].astype(np.float64);base.append(x/max(1e-12,float(np.linalg.norm(x))))
        if partial and not allow_partial:return None
        def norm(v):
            v=np.mean(np.stack(v),axis=0);n=float(np.linalg.norm(v));return frozen(v/max(n,1e-12))
        field=norm([h.field for h in receipts]);self_field=norm(base);fp=sha256(np.asarray(field,dtype='<f8').tobytes()+np.asarray(self_field,dtype='<f8').tobytes()).hexdigest()
        if not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
        return LexicalHierarchyReceipt(expected_lexical,expected_paths,q,tuple(receipts),width,mode,partial,field,self_field,fp)
    def verify(self,z,cue,context,*,expected_lexical,expected_paths,sense_limit=8,allow_partial=True):
        if type(z)is not LexicalHierarchyReceipt or not z.inferred or z.execution_permitted or z.lexical_pin!=expected_lexical or z.path_pin!=expected_paths:return False
        x=self.read(cue,context,expected_lexical=expected_lexical,expected_paths=expected_paths,width=z.width,mode=z.mode,sense_limit=sense_limit,allow_partial=allow_partial);return x is not None and x.lexical==z.lexical and x.partial==z.partial and x.field_pin==z.field_pin and np.array_equal(x.field,z.field) and np.array_equal(x.self_field,z.self_field)
