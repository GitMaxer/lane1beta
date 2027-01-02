"""Non-anticipating local prefix refinement of explicit score cells."""
from dataclasses import dataclass,field
import struct
import numpy as np
from .prepared_facet_metric import _validate
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds

@dataclass(frozen=True)
class ProgressiveDirectedResult:
    status:str
    winner:int|None
    possible:tuple
    depths:tuple
    codes:tuple
    lower:tuple
    upper:tuple
    logical_bits:int
    final_wire_bytes:int
    refinement_records:bytes
    evaluations:int
    engine:str
    execution_permitted:bool=field(default=False,init=False)

def _winner(lo,hi):
    i=int(np.argmin(hi));p=tuple(map(int,np.flatnonzero(lo<=hi[i])))
    return (i if len(p)==1 else None),p

def progressive_directed_read(prepared,points,*,budget_bits,policy='adaptive',max_depth=16,stop_when_certified=True):
    if type(prepared)is not PreparedDirectedScore or policy not in ('adaptive','fixed_uniform','fixed_query')or type(max_depth)is not int or not 1<=max_depth<=16 or type(stop_when_certified)is not bool:
        raise ValueError('explicit bounded progressive policy')
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=3 or not 1<=len(p)<=256 or p.shape[1:]!=(prepared.D//2,3)or type(budget_bits)is not int or not 0<=budget_bits<=len(p)*(prepared.D//2)*2*max_depth:
        raise ValueError('bounded explicit progressive observation inventory and quota')
    known,_=_validate(p);n,d=known.shape
    depths=np.zeros((n,d),dtype=np.int64);codes=np.zeros_like(depths)
    cells=[TriangleEnvelope((0,)*d,(0,)*d,engine='vectorized')for _ in range(n)]
    init=fast_bounds(prepared,tuple(cells));lo=np.array(init.lower);hi=np.array(init.upper);width=np.asarray(init.facet_width).copy();priority=width.copy()
    trace=bytearray();count=n
    while True:
        winner,possible=_winner(lo,hi)
        if winner is not None and stop_when_certified:break
        if len(trace)//5*2+2>budget_bits:break
        eligible=known&(depths<max_depth)
        if policy=='adaptive':
            active=np.zeros(n,bool);active[list(possible)]=True;eligible &= active[:,None]
            scores=width
        elif policy=='fixed_query':
            scores=priority*np.exp2(-depths)
        else:
            # Uniform depth across all disclosed observed facets, query-sensitive
            # stable tie break based on full simplex width (not hidden point).
            scores=-depths+priority/(2*max(float(np.max(priority)),1.))
        if not eligible.any():break
        idx=int(np.argmax(np.where(eligible,scores,-np.inf)));i,j=np.unravel_index(idx,depths.shape)
        k=int(depths[i,j])+1
        # The producer examines one explicitly requested observed source facet.
        next_cell=triangular_envelope(p[i,j][None,:],np.array([k]),engine='vectorized')
        code=next_cell.codes[0]
        if code>>2!=codes[i,j]:raise ValueError('non-nested actual source triangle prefix')
        child=code&3;trace.extend(struct.pack('!HBBB',int(i),int(j),k,child))
        depths[i,j]=k;codes[i,j]=code
        c=TriangleEnvelope(tuple(map(int,depths[i])),tuple(map(int,codes[i])),engine='vectorized');cells[i]=c
        v=fast_bounds(prepared,(c,));lo[i]=v.lower[0];hi[i]=v.upper[0];width[i]=v.facet_width[0];count+=1
    winner,possible=_winner(lo,hi)
    return ProgressiveDirectedResult('numeric_certificate_only'if winner is not None else'candidate_set_only',winner,possible,
           tuple(tuple(map(int,v))for v in depths),tuple(tuple(map(int,v))for v in codes),tuple(map(float,lo)),tuple(map(float,hi)),
           2*len(trace)//5,sum(len(encode_triangle_wire(c))for c in cells),bytes(trace),count,policy)
