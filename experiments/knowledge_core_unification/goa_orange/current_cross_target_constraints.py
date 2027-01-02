"""Current HKB conjunction decision using CSA31 exact current transport."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .current_cell_transport import transport_current_cell,CurrentCellTransport
from .cross_target_constraints import constraint_bank,decide_bounds,ConstraintDecision

@dataclass(frozen=True)
class CurrentConstraintResult:
    status:str
    transport:CurrentCellTransport|None=None
    joint:ConstraintDecision|None=None
    independent_chart:ConstraintDecision|None=None
    independent_interval:ConstraintDecision|None=None
    decision_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

def decide_current_constraints(body,proof,source,targets,request,wire,codec,C,t):
    try:bank=constraint_bank(C,t)
    except ValueError:return CurrentConstraintResult('invalid_constraints')
    U=np.vstack((bank.directions,np.eye(bank.directions.shape[1])));n=len(bank.directions)
    # One current G74 cell verification and same current map refit for the
    # union of all individual/certificate/axis support queries.
    a=transport_current_cell(body,proof,source,targets,request,wire,codec,U)
    if a.status!='numeric_candidate_bounds_only':return CurrentConstraintResult(a.status,transport=a)
    l,h=np.asarray(a.lower),np.asarray(a.upper);il,ih=np.asarray(a.independent_lower),np.asarray(a.independent_upper);D=bank.directions
    al,ah=l[n:],h[n:];amax=np.maximum(abs(al),abs(ah));pad=256*np.finfo(float).eps*np.maximum(1.,abs(D)@amax)
    bl=np.nextafter(np.maximum(D,0)@al+np.minimum(D,0)@ah-pad,-np.inf);bh=np.nextafter(np.maximum(D,0)@ah+np.minimum(D,0)@al+pad,np.inf)
    J=decide_bounds(l[:n],h[:n],C,t,bank,amax);I=decide_bounds(il[:n],ih[:n],C,t,bank,amax);B=decide_bounds(bl,bh,C,t,bank,amax)
    def wire_of(v):return dict(status=v.status,certificate=v.certificate,margin=v.margin)
    digest=sha256(encode(dict(version='goa.current-cross-target-constraint.v1',transport=a.decision_sha,constraints=np.asarray(C).tolist(),thresholds=np.asarray(t).tolist(),weights=bank.weights,denominator=bank.denominator,
        joint=wire_of(J),independent_chart=wire_of(I),independent_interval=wire_of(B)))).hexdigest()
    return CurrentConstraintResult('numerical_conjunction_only',a,J,I,B,digest)

def verify_current_constraint_decision(body,proof,source,targets,request,wire,codec,C,t,expected):
    if type(expected)is not CurrentConstraintResult or expected.status!='numerical_conjunction_only':return None
    now=decide_current_constraints(body,proof,source,targets,request,wire,codec,C,t)
    if now.status!=expected.status:return None
    fields=('decision_sha','joint','independent_chart','independent_interval')
    # Exact transport payload identity, not observational timing counters.
    transport_fields=('codec','cell_binding_sha','model_sha','decision_sha','lower','upper','independent_lower','independent_upper','logical_bits','coordinate_wire_bytes','receipt_wire_bytes','roles','pins')
    if type(expected.transport)is not CurrentCellTransport:return None
    return now if all(getattr(now,k)==getattr(expected,k)for k in fields)and all(getattr(now.transport,k)==getattr(expected.transport,k)for k in transport_fields)else None
