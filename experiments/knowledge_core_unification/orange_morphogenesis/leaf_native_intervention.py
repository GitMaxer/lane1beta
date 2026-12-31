"""M423: source-current leaf prediction -> detached HMT3 plane diagnostic.
Not an HMT2 executed rotation receipt: a new learned sparse leaf edit yields
an actual harmonic difference. Exactly one receiver plane is chosen by
largest native L2, independent of teacher/decoder output; this proposes a
bounded physical experiment only, not a deployed intervention or credit.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ziwago.core import native_causal_resonance as h
from .ordered_leaf_operator import bind_predicted_leaves
from .source_bound_leaf_operator import LeafOperatorReceipt,SourceBoundLeafOperator
from .hmt_prefix_composer import generation

@dataclass(frozen=True)
class LeafPlaneProposal:
    receipt:LeafOperatorReceipt
    source_address_sha:str
    predicted_address_sha:str
    encoder_generation:tuple
    max_native_norm:float
    action:h.PlaneAction
    execution_permitted:bool=False

def propose(owner,receipt,before,encoder,receiver,*,source_tick,max_native_norm):
    if type(owner)is not SourceBoundLeafOperator or not owner.verify(receipt,before,expected_owner=owner.owner):raise ValueError('current exact leaf evidence required')
    if not isinstance(receiver,h.HarmonicReceiver)or receiver.projection_sha!=h._digest(encoder.w_proj.detach().cpu().contiguous().numpy()):raise ValueError('current receiver projection required')
    cap=h.a._real(max_native_norm,'maximum native norm',h.EPS);tick=h.a._int(source_tick,'current owner tick');gen=generation(encoder)
    bins=bind_predicted_leaves(encoder,(before,receipt.output));x,y=receiver.geometry.encode(bins);d=y-x
    best=None
    for m in range(8):
        for p in range(4):
            v=d[m,2*p:2*p+2];q=receiver.maps[m,p]@v;norm=float(np.linalg.norm(q));rank=(norm,-m,-p)
            if best is None or rank>best[0]:best=(rank,m,p,v,q)
    rank,m,p,v,q=best;norm=rank[0]
    if norm<=h.EPS:return None
    scale=min(1.,cap/norm);act=h.PlaneAction(receiver.identity,receiver.owner,'leaf-proof:'+receipt.payload_pin,tick,m,p,receiver.zones[m],h.a._ro(v*scale),h.a._ro(q*scale),scale);h.validate_action(receiver,act)
    if gen!=generation(encoder)or not owner.verify(receipt,before,expected_owner=owner.owner):raise ValueError('source changed during proposal')
    return LeafPlaneProposal(receipt,sha256(bins[0].tobytes()).hexdigest(),sha256(bins[1].tobytes()).hexdigest(),gen,cap,act)

def verify(proposal,owner,before,encoder,receiver,*,source_tick):
    if type(proposal)is not LeafPlaneProposal or proposal.execution_permitted is not False:return False
    try:cur=propose(owner,proposal.receipt,before,encoder,receiver,source_tick=source_tick,max_native_norm=proposal.max_native_norm)
    except (ValueError,TypeError):return False
    return cur is not None and (cur.source_address_sha,cur.predicted_address_sha,cur.encoder_generation,cur.action.identity)==(proposal.source_address_sha,proposal.predicted_address_sha,proposal.encoder_generation,proposal.action.identity)
