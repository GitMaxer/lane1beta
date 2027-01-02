"""Compact deterministic replay commitment, not a standalone witness or authority."""
from dataclasses import dataclass,field
from hashlib import sha256
from hmac import compare_digest
from ..hkb.contract import encode
from .directed_score_bounds import PreparedDirectedScore
from .missing_calibrated_witness import MissingSetWitness,missing_set_witness,_wire_bary
from .candidate_set_calibration import CandidateSetCalibration
from .triangular_facet_geometry import TriangleEnvelope

_MAGIC=b'GMW2'
RECEIPT_BYTES=37

@dataclass(frozen=True)
class VerifiedMissingReplay:
    witness:MissingSetWitness
    receipt:bytes
    replayed:bool=field(default=True,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _input_doc(prepared,calibration,candidates,cells,known,set_engine):
    if (type(prepared)is not PreparedDirectedScore or type(calibration)is not CandidateSetCalibration or type(candidates)is not tuple or
        not 1<=len(candidates)<=32 or any(type(c)is not str or not 1<=len(c)<=256 for c in candidates)or len(set(candidates))!=len(candidates)or
        type(cells)is not tuple or type(known)is not tuple or len(candidates)!=len(cells)or len(cells)!=len(known)or
        set_engine not in ('independent','correlated_fast')):
        raise ValueError('bounded full replay inventory')
    d=prepared.D//2
    for cell,mask in zip(cells,known,strict=True):
        if (type(cell)is not TriangleEnvelope or type(mask)is not tuple or len(mask)!=d or len(cell.depths)!=d or
            any(type(v)is not bool for v in mask)or any(not v and k!=0 for v,k in zip(mask,cell.depths,strict=True))):
            raise ValueError('canonical missing full facet and prefix required')
    operands=lambda x:_wire_bary(x)
    return dict(schema='goa.missing-set-replay.v2',model_mode=prepared.mode,dimension=prepared.D,
        model=(operands(prepared.x),operands(prepared.theta),operands(prepared.mean),operands(prepared.scale),
               operands(prepared.a),operands(prepared.l),operands((prepared.constant,)),operands(prepared.yerr),
               tuple(operands(row)for row in prepared.simplex),operands(prepared.slack),operands(prepared.raw_bound)),
        candidates=candidates,calibration=(calibration.identity_sha,calibration.mode,calibration.risk,calibration.groups,calibration.order_rank,calibration.threshold),engine=set_engine,
        cells=tuple((c.depths,c.codes,mask)for c,mask in zip(cells,known,strict=True)))

def assemble_missing_replay_receipt(witness,prepared,calibration,*,candidates,cells,known,set_engine='independent'):
    """Assemble a claim; only independent replay verification proves it."""
    doc=_input_doc(prepared,calibration,candidates,cells,known,set_engine)
    if type(witness)is not MissingSetWitness or witness.candidate not in candidates:
        raise ValueError('explicit candidate witness needed')
    ordinal=candidates.index(witness.candidate)
    try:canonical=bytes.fromhex(witness.binding_sha)
    except ValueError as exc:raise ValueError('canonical witness SHA needed')from exc
    if len(canonical)!=32:raise ValueError('canonical witness SHA needed')
    doc['witness_sha']=canonical.hex();doc['ordinal']=ordinal
    return _MAGIC+bytes((ordinal,))+sha256(encode(doc)).digest()

def verify_missing_replay_receipt(receipt,prepared,calibration,*,candidates,cells,known,set_engine='independent'):
    """Recompute the original exact witness from shared numeric inputs; fail closed."""
    if type(receipt)is not bytes or len(receipt)!=RECEIPT_BYTES or not receipt.startswith(_MAGIC):
        raise ValueError('invalid missing replay receipt')
    _input_doc(prepared,calibration,candidates,cells,known,set_engine)
    if receipt[4]>=len(candidates):raise ValueError('invalid candidate ordinal')
    witness=missing_set_witness(prepared,calibration,candidates=candidates,cells=cells,known=known,set_engine=set_engine)
    if witness is None:raise ValueError('missing completion not constructively proved')
    expected=assemble_missing_replay_receipt(witness,prepared,calibration,candidates=candidates,cells=cells,known=known,set_engine=set_engine)
    if not compare_digest(receipt,expected):raise ValueError('mismatched or stale replay input')
    return VerifiedMissingReplay(witness,receipt)
