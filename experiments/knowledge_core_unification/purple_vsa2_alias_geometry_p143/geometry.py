"""Detached actual source geometry: raw receipt and qualified canonical roles."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_domain_alias_p139.alias import read_alias
from ..purple_vsa2_compositional_source_p113.composition import segments
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..global_merge.native_memory_response import unit

@dataclass(frozen=True)
class View:
    status:str
    sense:str|None=None
    role:int|None=None
    scope:str|None=None
    domains:tuple=()
    raw:bytes|None=None
    canonical:bytes|None=None
    source_pin:str|None=None
    execution_permitted:bool=False
    fact_authority:bool=False

def _prototypes(memory,kind,label):
    return tuple(sorted({r.view for r in memory.rows if r.kind==kind and memory.read(kind,r.view)==label},key=repr))
def _pooled(seq):return unit(np.mean(np.asarray(seq,dtype=float),axis=0))
def _prototype(views):
    return unit(np.mean([_pooled(v) for v in views],axis=0))
def carrier(blob):
    a=np.frombuffer(blob,dtype="<f8").reshape(5,64)
    return unit(sum(np.roll(v,shift) for v,shift in zip(a,(7,29,43,17,53))))

def project(grammar,lexical,domain,scope,connector,aware,tokens,spans,receipt,*,expected_source,expected_pins):
    q=read_alias(grammar,lexical,domain,scope,connector,aware,tokens,spans,receipt,
                 expected_source=expected_source,expected_pins=expected_pins)
    if q.status!="candidate_only":return View(q.status)
    targets=set()
    for d in q.domains:
        status,target=aware.aliases.support(q.lexical,d)
        targets.add(target if status=="qualified" else q.lexical)
    if len(targets)!=1:return View("ambiguous_canonical_surface")
    word=next(iter(targets));canon=_prototypes(lexical,"predicate",word)
    if len(canon)!=1:return View("ambiguous_canonical_action")
    # Actual source action from learned rule, not canonical label injected.
    _,mid,post=segments(tokens,spans);matching=set()
    for r in grammar.rules:
        if r.actor!=q.role or len(mid)<=len(r.before)+len(r.after) or mid[:len(r.before)]!=r.before or r.after and mid[-len(r.after):]!=r.after:continue
        z=mid[len(r.before):len(mid)-len(r.after)]
        if lexical.read("predicate",z)==q.lexical:matching.add(z)
    if len(matching)!=1:return View("ambiguous_raw_action")
    caps=_prototypes(scope,"scope",q.scope)
    if len(caps)!=1 or post[-len(caps[0]):]!=caps[0] or len(post)<=len(caps[0]):return View("ambiguous_scope_view")
    raw_marker=post[:-len(caps[0])]
    ds=[]
    for d in q.domains:
        v=_prototypes(domain,"predicate",d)
        if not v:return View("unknown_domain_view")
        ds.append(_prototype(v))
    role=arrange_slots(tokens,spans,q.role);a,p=unit(role[:64]),unit(role[64:128])
    raw=np.stack((a,p,_pooled(next(iter(matching))),_pooled(raw_marker),_pooled(caps[0])))
    canonical=np.stack((a,p,_pooled(canon[0]),unit(np.mean(ds,axis=0)),_prototype(caps)))
    return View("candidate_only",q.sense,q.role,q.scope,q.domains,raw.astype("<f8").tobytes(),
                canonical.astype("<f8").tobytes(),input_pin(tokens,spans))
