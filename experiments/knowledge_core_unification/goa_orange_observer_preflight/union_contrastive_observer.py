"""N50 explicit opt-in G108 union reissue for calibrated G105 observers.

The legacy N49 observer is unchanged. This route accepts only calibrated
CurrentSetProof; raw G105 stays legacy. Canonical advisory and exact source
proof metadata must match independently current G105, then the same N49
proof validations and N46 actual registered stock observer run. G108 may
choose its existing exact legacy fallback on incompatible union inventories;
this wrapper never bypasses it or claims an actual engine from wire bytes.
No native mapping, proof promotion, new receiver, scheduling or dose.
"""
from ..goa_orange_integration.current_contrastive_set import CurrentSetProof
from .contrastive_observer import _inspect_contrastive_observer,require


def inspect_union_current_contrastive_observer(body,*,proof,query,candidates,wire,receiver,query_group,max_reads=4096):
    require(type(proof)is CurrentSetProof,'union observer requires calibrated CurrentSetProof; raw rank remains legacy')
    return _inspect_contrastive_observer(body,proof=proof,query=query,candidates=candidates,wire=wire,receiver=receiver,
                                        query_group=query_group,max_reads=max_reads,engine='union')
