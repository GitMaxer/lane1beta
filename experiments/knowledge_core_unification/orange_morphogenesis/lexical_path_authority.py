"""M307 explicit composition of lexical source hypotheses and typed paths.
Same atlas identity, both current source pins. Never selects a sense using
oracle labels, never substitutes an unobserved path. A polysemous word
returns separate bounded hypotheses, not a single asserted conclusion.
"""
from dataclasses import dataclass
from .lexical_sense_authority import LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition

@dataclass(frozen=True)
class LexicalPathResult:
    lexical_pin:object
    path_pin:str
    lexical:object
    roles:tuple
    paths:tuple
    status:str
    inferred:bool=True
    execution_permitted:bool=False

class LexicalPathAuthority:
    def __init__(self,lexical,paths):
        if type(lexical)is not LexicalSenseAuthority or type(paths)is not TypedRelationComposition or lexical.atlas is not paths.atlas:raise ValueError('same typed atlas required')
        self.lexical=lexical;self.paths=paths
    def query(self,word_cue,context_cues,roles,*,expected_lexical,expected_paths,sense_limit=8):
        if not self.lexical.current(expected_lexical) or self.paths.pin()!=expected_paths:return None
        if type(sense_limit)is not int or not 1<=sense_limit<=8 or type(roles)is not tuple or not 1<=len(roles)<=3 or any(r not in self.paths.atlas._roles for r in roles):raise ValueError('bounded path composition')
        x=self.lexical.query(word_cue,context_cues,expected_pin=expected_lexical)
        if x is None:return None
        if x.membership_receipt is None or not x.hypotheses:return LexicalPathResult(expected_lexical,expected_paths,x,roles,(),'unresolved-membership')
        if len(x.hypotheses)>sense_limit:return LexicalPathResult(expected_lexical,expected_paths,x,roles,(),'sense-limit')
        out=[]
        for sid,score,proof in x.hypotheses:
            y=self.paths.query(sid,roles,expected_pin=expected_paths)
            if y is None:return None
            out.append((sid,score,proof,y))
        if not self.lexical.current(expected_lexical) or self.paths.pin()!=expected_paths:return None
        status='unresolved-path' if any(r[-1].status=='unresolved' for r in out) else ('ambiguous-sense' if len(out)>1 else 'single-observed-sense')
        return LexicalPathResult(expected_lexical,expected_paths,x,roles,tuple(out),status)
    def verify(self,result,word_cue,context_cues,*,expected_lexical,expected_paths,sense_limit=8):
        return type(result)is LexicalPathResult and result.lexical_pin==expected_lexical and result.path_pin==expected_paths and self.query(word_cue,context_cues,result.roles,expected_lexical=expected_lexical,expected_paths=expected_paths,sense_limit=sense_limit)==result
