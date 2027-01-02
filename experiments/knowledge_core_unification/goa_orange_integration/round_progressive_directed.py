"""One prefix-driven batch of requested facet refinements per local round."""
from dataclasses import dataclass,field
import struct
import numpy as np
from .prepared_facet_metric import _validate
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .progressive_directed_cells import _winner

@dataclass(frozen=True)
class RoundProgressiveResult:
    status:str
    winner:int|None
    possible:tuple
    depths:tuple
    codes:tuple
    lower:tuple
    upper:tuple
    logical_bits:int
    final_wire_bytes:int
    round_wire:bytes
    rounds:int
    evaluations:int
    engine:str
    execution_permitted:bool=field(default=False,init=False)

def replay_rounds(wire,n,d,max_depth=16):
    if type(wire)is not bytes or not 1<=n<=256 or not 1<=d<=64 or not 1<=max_depth<=16:raise ValueError('bounded round refinement wire')
    depths=np.zeros((n,d),dtype=np.int64);codes=np.zeros_like(depths);i=0;rounds=0
    while i<len(wire):
        if i+2>len(wire):raise ValueError('truncated round header')
        count=struct.unpack_from('!H',wire,i)[0];i+=2
        if not 1<=count<=64 or i+2*count>len(wire):raise ValueError('bounded complete round')
        visited=set()
        for _ in range(count):
            w=struct.unpack_from('!H',wire,i)[0];i+=2
            c=w>>8;f=(w>>2)&63;child=w&3
            if c>=n or f>=d or (c,f)in visited or depths[c,f]>=max_depth:raise ValueError('invalid duplicate or out-of-range refinement')
            visited.add((c,f));depths[c,f]+=1;codes[c,f]=codes[c,f]*4+child
        rounds+=1
    return depths,codes,rounds

def round_progressive_read(prepared,points,*,budget_bits,policy='adaptive',round_width=8,max_depth=16,stop_when_certified=True):
    if type(prepared)is not PreparedDirectedScore or policy not in ('adaptive','fixed_uniform','fixed_query')or type(round_width)is not int or not 1<=round_width<=64 or type(max_depth)is not int or not 1<=max_depth<=16 or type(stop_when_certified)is not bool:
        raise ValueError('explicit bounded round policy')
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=3 or not 1<=len(p)<=256 or p.shape[1:]!=(prepared.D//2,3)or type(budget_bits)is not int or not 0<=budget_bits<=len(p)*(prepared.D//2)*2*max_depth:
        raise ValueError('bounded explicit progressive observation inventory and quota')
    known,_=_validate(p);n,d=known.shape
    depths=np.zeros((n,d),dtype=np.int64);codes=np.zeros_like(depths)
    cells=[TriangleEnvelope((0,)*d,(0,)*d,engine='vectorized')for _ in range(n)]
    init=fast_bounds(prepared,tuple(cells));lo=np.array(init.lower);hi=np.array(init.upper);width=np.asarray(init.facet_width).copy();priority=width.copy()
    records=bytearray();count=n;bits=0;rounds=0
    while True:
        winner,possible=_winner(lo,hi)
        if winner is not None and stop_when_certified:break
        remaining=(budget_bits-bits)//2
        if remaining<=0:break
        eligible=known&(depths<max_depth)
        if policy=='adaptive':
            active=np.zeros(n,bool);active[list(possible)]=True;eligible &= active[:,None];scores=width
        elif policy=='fixed_query':scores=priority*np.exp2(-depths)
        else:scores=-depths+priority/(2*max(float(np.max(priority)),1.))
        ids=np.flatnonzero(eligible.ravel())
        if not len(ids):break
        choice=ids[np.argsort(-scores.ravel()[ids],kind='stable')[:min(round_width,remaining,len(ids))]]
        ci,fi=np.unravel_index(choice,depths.shape);next_depth=depths[ci,fi]+1
        # The complete round request is fixed before producer reveals any child.
        revealed=triangular_envelope(p[ci,fi],next_depth,engine='vectorized')
        words=[]
        for i,j,k,code in zip(ci,fi,next_depth,revealed.codes,strict=True):
            if code>>2!=codes[i,j]:raise ValueError('non-nested actual source triangle prefix')
            child=code&3;words.append((int(i)<<8)|(int(j)<<2)|child)
            depths[i,j]=k;codes[i,j]=code
        records.extend(struct.pack('!H',len(words)));records.extend(struct.pack('!'+'H'*len(words),*words));bits+=2*len(words);rounds+=1
        affected=np.unique(ci)
        for i in affected:cells[i]=TriangleEnvelope(tuple(map(int,depths[i])),tuple(map(int,codes[i])),engine='vectorized')
        v=fast_bounds(prepared,tuple(cells[i]for i in affected));lo[affected]=v.lower;hi[affected]=v.upper;width[affected]=v.facet_width;count+=len(affected)
    winner,possible=_winner(lo,hi)
    return RoundProgressiveResult('numeric_certificate_only'if winner is not None else'candidate_set_only',winner,possible,
           tuple(tuple(map(int,v))for v in depths),tuple(tuple(map(int,v))for v in codes),tuple(map(float,lo)),tuple(map(float,hi)),
           bits,sum(len(encode_triangle_wire(c))for c in cells),bytes(records),rounds,count,policy)
