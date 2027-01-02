"""Fractional phase transforms require lift or all possible winding branches."""
from dataclasses import dataclass,field
from math import gcd
import numpy as np
from .phase_arc_geometry import PhaseArcs,ResonanceInterval,_cos_interval,_weights,_frozen,TURN_PAD,SCORE_PAD

def _ratio(num,den):
    if type(num)is not int or type(den)is not int or not -16<=num<=16 or not 1<=den<=16:raise ValueError('bounded rational exponent')
    g=gcd(num,den);return num//g,den//g

@dataclass(frozen=True,eq=False)
class PhaseBranches:
    centers:np.ndarray=field(compare=False)
    radii:np.ndarray=field(compare=False)
    logical_bits:int
    branches:int
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        c=np.asarray(self.centers);r=np.asarray(self.radii)
        if type(self.branches)is not int or not 1<=self.branches<=16 or c.ndim!=2 or c.shape!=r.shape or c.shape[1]!=self.branches or not 1<=len(c)<=256:raise ValueError('bounded explicit phase branch inventory')
        c=np.asarray(c,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
        if not np.isfinite(c).all()or not np.isfinite(r).all()or(c<0).any()or(c>=1).any()or(r<0).any()or(r>.5).any()or type(self.logical_bits)is not int or not 0<=self.logical_bits<=8192:raise ValueError('canonical bounded phase branches')
        object.__setattr__(self,'centers',_frozen(c.copy()));object.__setattr__(self,'radii',_frozen(r.copy()))

def fractional_wrapped_branches(arcs,num,den):
    if type(arcs)is not PhaseArcs:raise ValueError('explicit circular domain')
    m,n=_ratio(num,den);ratio=m/n
    if m==0:return PhaseBranches(_frozen(np.zeros((len(arcs.center),1))),_frozen(np.zeros((len(arcs.center),1))),arcs.logical_bits,1)
    # Any integer turn removed by wrapping could be one of n residue
    # classes under rational scaling. Keep all; do not choose a branch.
    centers=np.remainder(ratio*arcs.center[:,None]+np.arange(n)[None,:]/n,1.);centers=np.where(centers>=1.,0.,centers)
    radii=np.broadcast_to(np.minimum(.5,abs(ratio)*arcs.radius+TURN_PAD)[:,None],centers.shape).copy()
    return PhaseBranches(_frozen(centers),_frozen(radii),arcs.logical_bits,n)

def branch_resonance(query,branches,*,weights=None):
    if type(query)is not PhaseArcs or type(branches)is not PhaseBranches or branches.centers.shape!=branches.radii.shape or branches.centers.shape!=(len(query.center),branches.branches):raise ValueError('compatible explicit phase branch domains')
    if not 1<=branches.branches<=16 or not np.isfinite(branches.centers).all()or not np.isfinite(branches.radii).all()or(branches.radii<0).any()or(branches.radii>.5).any():raise ValueError('bounded phase branches')
    w=_weights(weights,len(query.center))
    lo,hi=_cos_interval(query.center[:,None]-branches.centers,np.minimum(.5,query.radius[:,None]+branches.radii+TURN_PAD))
    return ResonanceInterval(max(-1.,float(w@lo.min(-1))-SCORE_PAD),min(1.,float(w@hi.max(-1))+SCORE_PAD))

@dataclass(frozen=True,eq=False)
class LiftedPhaseCell:
    lo:np.ndarray=field(compare=False)
    hi:np.ndarray=field(compare=False)
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        a,b=np.asarray(self.lo),np.asarray(self.hi)
        if a.ndim!=1 or a.shape!=b.shape or not 1<=len(a)<=256:raise ValueError('bounded lifted phase domain')
        a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
        if not np.isfinite(a).all()or not np.isfinite(b).all()or(a>b).any()or(np.abs(a)>1e6).any()or(np.abs(b)>1e6).any()or type(self.logical_bits)is not int or not 0<=self.logical_bits<=8192:raise ValueError('bounded lifted phase interval')
        object.__setattr__(self,'lo',_frozen(a.copy()));object.__setattr__(self,'hi',_frozen(b.copy()))

def _observed(turns,phase_bits,winding_bits):
    p=np.asarray(turns)
    if p.ndim!=1 or not 1<=len(p)<=256 or type(phase_bits)is not int or not 0<=phase_bits<=16 or type(winding_bits)is not int or not 1<=winding_bits<=12:raise ValueError('bounded lifted precision')
    p=np.asarray(p,dtype=np.float64)
    if not np.isfinite(p).all():raise ValueError('lift requires actual observed unwrapped phase')
    W=1<<(winding_bits-1)
    if (p<-W).any()or(p>=W).any():raise ValueError('observed winding outside declared range')
    return p,W

def lifted_phase_cell(turns,phase_bits,winding_bits):
    p,W=_observed(turns,phase_bits,winding_bits);L=1<<phase_bits
    # Classify the global dyadic integer first. Computing p-floor(p)
    # separately can round a negative nextafter boundary into the wrong
    # cell; exact power-of-two scaling preserves the represented side.
    index=np.floor(p*L).astype(np.int64)
    w=np.floor_divide(index,L);code=np.remainder(index,L)
    return LiftedPhaseCell(w+code/L,w+(code+1)/L,len(p)*(phase_bits+winding_bits))

def uniform_lifted_cell(turns,phase_bits,winding_bits):
    p,W=_observed(turns,phase_bits,winding_bits)
    L=1<<phase_bits;code=np.floor(p*L)+W*L
    return LiftedPhaseCell(-W+code/L,-W+(code+1)/L,len(p)*(phase_bits+winding_bits))

def fractional_lifted_arc(cell,num,den):
    if type(cell)is not LiftedPhaseCell:raise ValueError('actual declared lifted interval required')
    m,n=_ratio(num,den);ratio=m/n
    if m==0:return PhaseArcs(np.zeros(len(cell.lo)),np.zeros(len(cell.lo)),cell.logical_bits)
    a=ratio*cell.lo;b=ratio*cell.hi
    center=np.remainder((a+b)*.5,1.)
    # Absolute arithmetic guard on original lifted operands, not only
    # wrapped residual. Full circle when image covers ≥one turn.
    pad=TURN_PAD+64*np.finfo(float).eps*np.maximum(1.,np.maximum(np.abs(a),np.abs(b)))
    return PhaseArcs(center,np.minimum(.5,np.abs(b-a)*.5+pad),cell.logical_bits)
