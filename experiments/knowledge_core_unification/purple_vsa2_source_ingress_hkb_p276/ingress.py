"""Read-only verified observed source->token geometry bridge, no fact inference."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import make_plan
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import input_pin

def pin(p):
 if type(p) is not str or len(p)!=64 or any(c not in '0123456789abcdef' for c in p):raise ValueError('invalid trusted digest')
 return p
@dataclass(frozen=True,slots=True)
class Receipt:
 source_sha:str
 tokenizer_pin:str
 operator_pin:str
 plan_sha:str
 spans:tuple[tuple[int,int],tuple[int,int]]
 view_sha:str

def issue(text,ids,spans,*,source_pin,tokenizer_pin,operator_pin,split,encode,project,stop=()):
 source_pin=pin(source_pin);operator_pin=pin(operator_pin)
 p=make_plan(text,tokenizer_pin,split,encode,ids,stop)
 if p.input_digest!=source_pin:raise ValueError('foreign observed source')
 if type(spans) not in (tuple,list) or len(spans)!=2 or any(type(s) not in (tuple,list) or len(s)!=2 or any(type(i) is not int for i in s) for s in spans):raise ValueError('explicit two occurrence spans required')
 s0,s1=tuple(spans[0]),tuple(spans[1]);a,b=s0;c,d=s1;cuts={0};n=0
 for s in p.spans:n+=len(s.ids);cuts.add(n)
 if not 0<=a<b<=c<d<=n or not {a,b,c,d}.issubset(cuts):raise ValueError('partial or overlapping source spans')
 v=np.stack([np.asarray(project(i),dtype='<f4').reshape(-1) for i in p.ids]);sp=(s0,s1);view=input_pin(v,sp);v.flags.writeable=False
 return Receipt(source_pin,tokenizer_pin,operator_pin,p.digest,sp,view),v

def verified_view(receipt,text,ids,*,source_pin,tokenizer_pin,operator_pin,split,encode,project,stop=(),expected_view):
 if type(receipt) is not Receipt:raise ValueError('untyped receipt')
 if receipt.view_sha!=pin(expected_view):raise ValueError('foreign independently observed view')
 fresh,v=issue(text,ids,receipt.spans,source_pin=source_pin,tokenizer_pin=tokenizer_pin,operator_pin=operator_pin,split=split,encode=encode,project=project,stop=stop)
 if fresh!=receipt:raise ValueError('stale or foreign source projection')
 return v,fresh.spans
