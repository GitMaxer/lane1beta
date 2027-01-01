"""Detached public hypothesis lane, exact issued numeric M and live source.
No output is a new Observation, token, logit, command, or action permit.
The caller supplies actual trusted bodies; a message cannot introduce authority.
"""
from dataclasses import asdict,replace
from hashlib import sha256
from ..hkb.contract import Query,encode,require
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import Request,FEATURES
from ..purple_hkb_deep_law_jan01.law import HistoryIndex,Result,recover
from ..purple_hkb_fast_tape_jan01.law import TapeLaw,predict
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_unified_carrier_jan01.bridge import CARRIERS,state
from ..purple_hkb_public_interface_jan01.interface import BodyInterface

class _IssuedM:
    """One exact issued M, not a reconstruction from source fields."""
    def __init__(self,body):
        self.body=body;self.owner=body.owner
        self.issued=body.gate.issued if type(body)is BodyInterface else body.issued
    def current(self):return self.issued.current()
    def content_current(self):return self.current()
    def recover(self,key):
        if not self.current():return 'stale_or_pending',None
        if type(self.body)is BodyInterface:return self.issued.memory.recover(key)
        return self.issued.read_batch((key,))[0]

def _binding(body):
    ep,gen,directory=state(body)
    require(directory is not None,'current authoritative source directory')
    return dict(owner=body.owner._owner.namespace,source_epoch=ep,memory_generation=gen,source_directory=directory)

def _keys(req):
    require(type(req)is Request,'typed request')
    keys=(req.first,req.second,req.target)
    for k in keys:
        require(type(k)is tuple and len(k)==7,'typed source address')
        # Parse independently: bounds and field types cannot come from a peer.
        Query.parse(_probe(k).wire())
    return keys

def _law_binding(observer,law):
    if type(observer)is not Observer or type(law)is not TapeLaw:return None
    if not observer.law_ready(law):return None
    return dict(authority=_binding(observer.body),feature=law.feature,digest=law.digest,semantic=law.semantic.hex(),
                provenance=law.proof,version=law.version,fit_count=law.fit_count,cal_count=law.cal_count,cal_max=law.cal_max)

def issue(body,req,feature,observer=None,law=None):
    require(type(body)in CARRIERS and type(feature)is int and feature in FEATURES,'trusted carrier and supported feature')
    keys=_keys(req);binding=_binding(body);model=_law_binding(observer,law)
    # This read is separately preserved, even when geometry/law is unavailable.
    source=body.read(_probe(keys[2]).wire());result=Result('pending_memory',feature);prefix_proofs=()
    if binding['memory_generation'] is not None:
        m=_IssuedM(body);history=HistoryIndex.issue(body.owner,capacity=4096)
        result=predict(m,req,feature,law if model is not None else None,history)
        if result.status=='hypothesis':
            # Both prefix links must also be physically represented by the
            # issued local numeric M. Source evidence alone is not a vector.
            a,b=(recover(m,k)for k in keys[:2])
            if a is None or b is None:result=Result('unrecoverable_prefix',feature)
            else:
                prefix_proofs=tuple((k,r[1])for k,r in zip(keys[:2],(a,b),strict=True))
    require(binding==_binding(body),'changed source during law exchange')
    if model is not None:require(model==_law_binding(observer,law),'changed training evidence')
    # No model provenance on a fact. Model identity is only used for an
    # actual hypothesis, including its nonprobabilistic calibration residual.
    actual_model=model if result.status=='hypothesis'else None
    lane=asdict(result)|dict(source_authority=False,token_id=None,logit=None,physical_state=None,confidence=None)
    return encode(dict(version='hkb.hypothesis-exchange.v1',binding=binding,
                request_sha=sha256(encode([keys,feature])).hexdigest(),
                factual=asdict(source),prefix_geometry_proofs=prefix_proofs,
                model=actual_model,result=lane,execution_permitted=False,
                source_authority=False))

def verify(raw,body,req,feature,observer=None,law=None):
    # Recompute on independent current caller-selected authority, not peer
    # model/object/pins. Exact bytes only for same carrier and source cut.
    try:
        if type(raw)is not bytes or len(raw)>1<<20:return False
        return raw==issue(body,req,feature,observer,law)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
