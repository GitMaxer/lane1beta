"""M309 source-current lexical composition to bounded rich field.
Only fully qualified single observed sense is currently eligible. Every
path must be complete over observed inventory. Distinguish empty/refusal;
never infer world-negation. No source truth or output token is supplied by
caller. Field remains an inferred geometric read, not observed fact/action.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .lexical_path_authority import LexicalPathAuthority,LexicalPathResult
from .knowledge_numeric_primitives import frozen

@dataclass(frozen=True,eq=False)
class PathFieldReceipt:
    lexical_pin:object
    path_pin:str
    query:LexicalPathResult
    kind:str
    field:np.ndarray
    field_pin:str
    inferred:bool=True
    execution_permitted:bool=False

class LexicalPathField:
    def __init__(self,authority,*,width=256):
        if type(authority)is not LexicalPathAuthority or type(width)is not int or width not in (256,512) or width>authority.paths.atlas.width:raise ValueError('bounded path field')
        self.authority=authority;self.width=width
    def read(self,word_cue,context_cues,roles,*,expected_lexical,expected_paths,kind='composed'):
        if kind not in ('endpoint','composed'):raise ValueError('explicit field kind')
        a=self.authority;x=a.query(word_cue,context_cues,roles,expected_lexical=expected_lexical,expected_paths=expected_paths)
        if x is None or x.status!='single-observed-sense' or len(x.paths)!=1 or not a.verify(x,word_cue,context_cues,expected_lexical=expected_lexical,expected_paths=expected_paths):return None
        result=x.paths[0][-1];assert result.status=='complete-observed-inventory';atlas=a.paths.atlas;w=self.width;v=np.zeros(w,dtype=np.float64)
        for path in result.paths:
            # Endpoints share geometry across independent source paths. An
            # intermediate position binding adds trajectory detail without
            # replacing the endpoint attractor. No root/lexical identity.
            v+=atlas.contribution(roles[-1],path[-1])[:w]
            if kind=='composed':
                for j,(role,subject) in enumerate(zip(roles[:-1],path[1:-1])):
                    rng=np.random.default_rng(309000+j);order=rng.permutation(w);sign=rng.choice((-1,1),size=w);v+=.25*atlas.contribution(role,subject)[:w][order]*sign
        norm=float(np.linalg.norm(v));v=frozen(v/norm if norm>0. else v);fp=sha256(np.asarray(v,dtype='<f8').tobytes()).hexdigest()
        if not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
        return PathFieldReceipt(expected_lexical,expected_paths,x,kind,v,fp)
    def verify(self,receipt,word_cue,context_cues,*,expected_lexical,expected_paths):
        if type(receipt)is not PathFieldReceipt or receipt.execution_permitted or not receipt.inferred or receipt.lexical_pin!=expected_lexical or receipt.path_pin!=expected_paths:return False
        x=self.read(word_cue,context_cues,receipt.query.roles,expected_lexical=expected_lexical,expected_paths=expected_paths,kind=receipt.kind)
        return x is not None and x.query==receipt.query and x.field_pin==receipt.field_pin and np.array_equal(x.field,receipt.field)
