"""Current source phase pair compact certificate, deterministic cold reissue."""
from ..hkb.contract import encode
from .current_phase_image import CurrentPhasePair,issue_current_phase_pair
from .phase_fractional_geometry import _ratio
from .triangular_facet_wire import decode_triangle_wire

def _meta(receipt):
    if type(receipt)is not CurrentPhasePair:raise ValueError('typed current phase pair')
    s=receipt.source
    return dict(version='goa.current-phase-pair-wire.v1',namespace=receipt.namespace,scope=receipt.scope_sha,query=receipt.query_sha,anchor=receipt.anchor,identity=receipt.identity,
        basis_a=receipt.basis_a_sha,basis_b=receipt.basis_b_sha,ratio=receipt.ratio,requested_depths=receipt.requested_depths,missing=receipt.missing_policy,
        source=dict(block=s.block,status=s.status,frame=s.frame_sha,pins=s.pins,role=s.role),binding=receipt.binding_sha)

def phase_pair_wire(receipt):
    meta=_meta(receipt);ratio=_ratio(*receipt.ratio)
    if ratio!=receipt.ratio:raise ValueError('canonical phase ratio')
    p=receipt.cell_packet;decode_triangle_wire(p,engine='vectorized')
    raw=encode(meta)
    if len(raw)>128<<10:raise ValueError('phase pair metadata cap')
    return b'GPI1'+len(raw).to_bytes(4,'big')+bytes((ratio[0]+16,ratio[1]))+raw+p

def full_phase_pair_json(receipt):
    # Strong comparable source metadata plus all actual numeric envelope
    # values; compare also raw binary numeric lower byte bound.
    return encode(dict(_meta(receipt),cell=receipt.cell_packet.hex(),a=receipt.a_bounds,b=receipt.b_bounds,independent=receipt.independent_lift,shared=receipt.shared_lift,
        independent_score=receipt.independent_score,shared_score=receipt.shared_score))

def phase_pair_numeric_bytes(receipt):
    # 8 arrays of plane coordinates, four scalar score bounds, float64.
    return 8*(8*len(receipt.a_bounds[0])+4)

def verify_phase_pair_wire(body,*,namespace,spec,request,basis_a,basis_b,wire,expected_ratio,expected_depths,expected_missing='free'):
    expected=_ratio(*expected_ratio)
    if type(wire)is not bytes or not 16<=len(wire)<=(128<<10)+311 or wire[:4]!=b'GPI1':raise ValueError('bounded phase pair wire')
    n=int.from_bytes(wire[4:8],'big')
    ratio=_ratio(wire[8]-16,wire[9])
    if ratio!=(wire[8]-16,wire[9])or ratio!=expected:raise ValueError('unexpected or noncanonical fractional ratio')
    if not 1<=n<=128<<10 or 10+n>=len(wire):raise ValueError('bounded phase metadata')
    e=decode_triangle_wire(wire[10+n:],engine='vectorized')
    now=issue_current_phase_pair(body,namespace=namespace,spec=spec,request=request,basis_a=basis_a,basis_b=basis_b,depths=expected_depths,ratio=ratio,missing=expected_missing)
    if now is None or phase_pair_wire(now)!=wire:return None
    return now
