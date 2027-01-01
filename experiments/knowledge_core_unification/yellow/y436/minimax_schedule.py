"""Exact source-free temporal slot planning for current Y431 branch maps.

Minimax objective is an upper envelope on *unnormalized* x dose for all
bounded declared channels. Packet-specific global scaling is done after the
immutable map is selected; no source or answer tunes scheduling.
"""
from dataclasses import dataclass,field
from fractions import Fraction
from itertools import product, combinations
from hashlib import sha256
from numbers import Integral,Real
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket


def _hash(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _checked_codecs(codecs):
    codecs=tuple(codecs)
    if len(codecs)!=2 or any(type(c) is not BranchCodec for c in codecs):raise ValueError('two exact native branch maps required')
    for c in codecs:
        if type(c.k) is not int or type(c.width) is not int or not 1<=c.k<=c.width<=128:raise ValueError('branch dimensions')
        if len(c.gains)!=c.k or len(c.electrodes)!=c.k or len(set(c.electrodes))!=c.k or any(type(i) is not int or not 0<=i<c.width for i in c.electrodes):raise ValueError('unique physical electrodes')
        if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<=1e-6 for v in c.gains):raise ValueError('strictly positive gain')
        if any(type(p) is not int or not 0<=p<128 for p in c.positions) or len(set(c.positions))!=len(c.positions):raise ValueError('declared channel positions')
        if not isinstance(c.map_sha,str) or len(c.map_sha)!=64 or any(v not in '0123456789abcdef' for v in c.map_sha):raise ValueError('native map SHA')
    return codecs


def _opportunities(opportunities,codecs):
    a=np.asarray(opportunities)
    if a.dtype!=np.bool_ or a.ndim!=3 or not 1<=a.shape[0]<=128 or a.shape[1]!=2 or not all(c.k==a.shape[2] for c in codecs):raise ValueError('explicit Boolean opportunity tensor [tick,2,k]')
    return a.copy()


def _compositions(caps,total,limit):
    out=[]
    suffix=[0]*(len(caps)+1)
    for i in range(len(caps)-1,-1,-1):suffix[i]=suffix[i+1]+caps[i]
    def visit(i,left,prefix):
        if i==len(caps):
            if left==0:
                out.append(tuple(prefix))
                if len(out)>limit:raise ValueError('exact count search exceeds bound')
            return
        for k in range(max(0,left-suffix[i+1]),min(caps[i],left)+1):visit(i+1,left-k,prefix+(k,))
    visit(0,total,())
    return out


@dataclass(frozen=True)
class TemporalMap:
    codecs: tuple
    support_version: str
    opportunities: tuple
    assignments: tuple  # per column (position, tick, branch)
    counts: tuple
    peak_raw_bound: tuple[int,int]
    total_raw_bound: tuple[int,int]
    searched_counts: int
    method: str
    min_active_facets: int
    map_sha: str

    @property
    def ticks(self):return len(self.opportunities)

    def verify_opportunities(self,actual):
        actual=_opportunities(actual,self.codecs)
        if actual.shape!=np.asarray(self.opportunities).shape:raise ValueError('changed opportunity horizon')
        for z,rows in enumerate(self.assignments):
            if any(not actual[t,z,b] for p,t,b in rows):raise ValueError('missing assigned physical opportunity')

    def verify_trees(self,trees):
        if len(trees)!=2:raise ValueError('exact two native trees')
        for c,tr in zip(self.codecs,trees):c.verify(tr)


def plan(codecs,opportunities,*,support_version,method='minimax',min_active_facets=0,max_count_pairs=2_000_000):
    """Globally exact minimax of per-tick sum(1/g) across selected slots.

    Declared channels are bounded by one; unit load saturates this relaxed
    box envelope. For fixed count on any tick/column, largest available gains
    minimize cost. Exact Fraction arithmetic over represented gains resolves
    count comparisons; arbitrary-sparse normalized worst peak is trivially dose.
    """
    codecs=_checked_codecs(codecs);op=_opportunities(opportunities,codecs);T=len(op)
    if not isinstance(support_version,str) or not support_version or len(support_version)>256:raise ValueError('explicit declared support version')
    if isinstance(max_count_pairs,bool) or type(max_count_pairs) is not int or not 1<=max_count_pairs<=2_000_000:raise ValueError('bounded exact search')
    if type(min_active_facets) is not int or not 0<=min_active_facets<=64:raise ValueError('explicit minimum active facet count')
    if method=='facet':
        if not 2<=min_active_facets<=sum(len(c.positions)//4 for c in codecs):raise ValueError('facet scheduling requires explicit minimum active facet support')
        if any(any(set(p%4 for p in c.positions if p//4==f)!=set(range(4)) for f in {p//4 for p in c.positions}) for c in codecs):raise ValueError('complete declared facets required')
    gains=tuple(tuple(Fraction(1,1)/Fraction.from_float(float(g)) for g in c.gains) for c in codecs)
    choices=[];prefix=[]
    for z in range(2):
        cs=[];ps=[]
        for t in range(T):
            order=tuple(sorted(map(int,np.flatnonzero(op[t,z])),key=lambda b:(gains[z][b],b)))
            cs.append(order);ps.append(tuple(sum((gains[z][b] for b in order[:n]),Fraction()) for n in range(len(order)+1)))
        choices.append(cs);prefix.append(ps)
    if method=='row':
        allocations=[];counts=[];costs=[Fraction() for _ in range(T)]
        for z,c in enumerate(codecs):
            rows=[];cnt=[0]*T
            # Exact Y431 fixed row-major positions; missing old opportunity refuses.
            for i,p in enumerate(c.positions):
                t,b=divmod(i,c.k)
                if t>=T or not op[t,z,b]:raise ValueError('row schedule missing physical opportunity')
                rows.append((p,t,b));cnt[t]+=1;costs[t]+=gains[z][b]
            allocations.append(tuple(rows));counts.append(tuple(cnt))
        peak=max(costs);total=sum(costs,Fraction());searched=1
    elif method in ('minimax','facet'):
        compositions=[_compositions(tuple(len(c) for c in choices[z]),len(codecs[z].positions),max_count_pairs) for z in range(2)]
        searched=len(compositions[0])*len(compositions[1])
        if not searched:raise ValueError('insufficient physical opportunities for declared support')
        if searched>max_count_pairs:raise ValueError('exact count-pair search exceeds bound')
        best=None; best_poles=None
        for a,b in product(*compositions):
            costs=tuple(prefix[0][t][a[t]]+prefix[1][t][b[t]] for t in range(T))
            key=(max(costs),sum(costs,Fraction()),a,b)
            if best is not None and key>=best:continue
            poles=None
            if method=='facet':
                pp=[_compositions(tuple(i//3 for i in count),len(c.positions)//4,max_count_pairs) for count,c in zip((a,b),codecs)]
                if len(pp[0])*len(pp[1])>max_count_pairs:raise ValueError('exact pole-count search bound')
                poles=next(((x,y) for x,y in product(*pp) if all(x[t]+y[t]<min_active_facets for t in range(T))),None)
                if poles is None:continue
            best=key;best_poles=poles
        if best is None:raise ValueError('no schedule satisfies declared facet/opportunity bound')
        peak,total,*counts=best
        allocations=[]
        for z,c in enumerate(codecs):
            # Fixed deterministic round-robin across ticks disperses consecutive
            # factual channels; no source mask or values enter assignment.
            if method=='facet':
                # Each 3-pole simplex is placed in one tick on distinct branches.
                # Fewer pole-bearing facets than minimum active support per tick
                # ensures some factual pole mass remains outside every tick.
                facets=iter(sorted({p//4 for p in c.positions}));placed=[]
                for t,n in enumerate(best_poles[z]):
                    for j in range(n):
                        f=next(facets)
                        placed.extend((4*f+p,t,choices[z][t][3*j+p]) for p in range(3))
                level_slots=[(t,choices[z][t][3*best_poles[z][t]+j]) for j in range(c.k) for t in range(T) if 3*best_poles[z][t]+j<counts[z][t]]
                placed.extend((p,t,b) for p,(t,b) in zip(sorted(p for p in c.positions if p%4==3),level_slots,strict=True))
                allocations.append(tuple(sorted(placed)))
            else:
                slots=[(t,choices[z][t][j]) for j in range(c.k) for t in range(T) if j<counts[z][t]]
                allocations.append(tuple((p,t,b) for p,(t,b) in zip(c.positions,slots,strict=True)))
    else:raise ValueError('schedule method')
    op_tuple=tuple(tuple(tuple(map(bool,r)) for r in tick) for tick in op)
    allocations=tuple(allocations);counts=tuple(counts)
    pin=_hash([support_version,[(c.map_sha,c.positions,c.electrodes,c.gains,c.width,c.k) for c in codecs],op_tuple,allocations,method,min_active_facets])
    return TemporalMap(codecs,support_version,op_tuple,allocations,counts,(peak.numerator,peak.denominator),(total.numerator,total.denominator),searched,method,min_active_facets,pin)


def _validate_map(mapping):
    if type(mapping) is not TemporalMap:raise ValueError('exact temporal map required')
    if mapping!=plan(mapping.codecs,np.asarray(mapping.opportunities),support_version=mapping.support_version,method=mapping.method,min_active_facets=mapping.min_active_facets):raise ValueError('altered source-free temporal map')


def _schedule_values(mapping,field,dose,*,mode='temporal'):
    _validate_map(mapping)
    if isinstance(dose,bool) or not isinstance(dose,Real) or not math.isfinite(dose) or dose<=0:raise ValueError('positive dose')
    x=np.asarray(field,dtype=np.float64)
    if x.shape!=(2,128) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1):raise ValueError('bounded factual channels')
    if mapping.method=='facet':
        f=x.reshape(64,4);present=np.any(f!=0,axis=1)
        if int(present.sum())<mapping.min_active_facets or np.any(abs(f[present,:3].sum(1)-1)>1.e-8):raise ValueError('declared minimum active simplex support absent')
    raw=[]
    for z,c in enumerate(mapping.codecs):
        mask=np.zeros(128,dtype=bool);mask[list(c.positions)]=True
        if np.any(x[z,~mask]!=0):raise ValueError('missing declared support')
        a=np.zeros((mapping.ticks,c.width),dtype=np.float64)
        for p,t,b in mapping.assignments[z]:a[t,c.electrodes[b]]=x[z,p]/c.gains[b]
        raw.append(a)
    mass=sum(float(a.sum()) for a in raw)
    if not mass>0 or not math.isfinite(mass):raise ValueError('nonzero factual mass required')
    scale=float(dose/mass)
    if not scale>0 or not math.isfinite(scale):raise ValueError('unrepresentable scale')
    drives=[a*scale for a in raw]
    if mode=='sham':
        # Permute x-input values, not branch current, in each occupied physical
        # tick and column. This preserves exact multiset, slot opportunities,
        # per-tick configured dose, and total dose. Wrong inverse is intentional.
        for z,c in enumerate(mapping.codecs):
            for t in range(mapping.ticks):
                electrodes=[c.electrodes[b] for p,tt,b in mapping.assignments[z] if tt==t]
                drives[z][t,electrodes]=drives[z][t,electrodes[::-1]]
    elif mode!='temporal':raise ValueError('mode')
    if any(not np.isfinite(a).all() or np.any(a<0) for a in drives):raise ValueError('unrepresentable drive')
    # Reject underflow of factual channels rather than emit silent omissions.
    if mode=='temporal':
        for z,c in enumerate(mapping.codecs):
            for p,t,b in mapping.assignments[z]:
                if x[z,p]>0 and drives[z][t,c.electrodes[b]]<=0:raise ValueError('factual channel underflow')
    # The next native seam stores FP32. Reject cast overflow/underflow before
    # presenting any schedule as eligible, including matched sham channels.
    with np.errstate(over='ignore',under='ignore'):
        for a in drives:
            fp=a.astype(np.float32)
            if not np.isfinite(fp).all() or np.any((a>0)&(fp<=0)):raise ValueError('native FP32 drive unrepresentable')
    for a in drives:a.setflags(write=False)
    return tuple(drives),scale


@dataclass(frozen=True)
class PacketPin:
    """Independent process-local live-owner/source pin, not a write lease."""
    qualified: QualifiedPacket
    owner_instance: int
    owner_ref: object=field(repr=False,compare=False)

    @classmethod
    def capture(cls,qualified,memory):
        if type(qualified) is not QualifiedPacket:raise ValueError('actual source qualified packet')
        qualified.validate(memory)
        return cls(qualified,id(memory.owner),memory.owner)

    def verify(self,qualified,memory):
        if self.owner_ref is not memory.owner or self.owner_instance!=id(memory.owner) or self.qualified!=qualified:raise ValueError('changed live owner or source pin')
        qualified.validate(memory)


def schedule(mapping,qualified,memory,*,pin,dose,actual_opportunities,mode='temporal'):
    if type(qualified) is not QualifiedPacket:raise ValueError('actual source qualified packet')
    if type(pin) is not PacketPin:raise ValueError('independent source pin required')
    pin.verify(qualified,memory)
    packet=qualified.validate(memory);before=packet.payload
    mapping.verify_opportunities(actual_opportunities)
    drives,scale=_schedule_values(mapping,packet.h().reshape(2,128),dose,mode=mode)
    pin.verify(qualified,memory)
    if qualified.validate(memory)!=packet or packet.payload!=before:raise ValueError('source changed during scheduling')
    return drives,scale


def inverse(mapping,drives,scale):
    """Inverse at configured x-input ONLY; not native branch voltage decoder."""
    if not math.isfinite(scale) or scale<=0:raise ValueError('valid scale')
    if len(drives)!=2:raise ValueError('two drives')
    out=np.zeros((2,128),dtype=np.float64)
    for z,c in enumerate(mapping.codecs):
        a=np.asarray(drives[z]);used=np.zeros((mapping.ticks,c.width),dtype=bool)
        if a.shape!=used.shape or not np.isfinite(a).all():raise ValueError('drive shape/finite')
        for p,t,b in mapping.assignments[z]:
            j=c.electrodes[b];used[t,j]=True;out[z,p]=a[t,j]*c.gains[b]/scale
        if np.any(a[~used]!=0):raise ValueError('unassigned physical drive')
    return out


def vertex_peak_ratio(mapping,active_facets=4):
    """Evaluate every simplex-vertex × level endpoint for declared facets.

    For a fixed number of observed facets, the positive-denominator linear
    fractional peak ratio reaches a maximum at some vertex. This finite FP64
    enumeration evaluates that mathematical family; it is not exact rational
    certification and not the optimized raw envelope objective above.
    """
    facets={}
    for z,c in enumerate(mapping.codecs):
        for p,t,b in mapping.assignments[z]:facets.setdefault((z,p//4),{})[p%4]=(t,1./c.gains[b])
    if any(sorted(f)!=list(range(4)) for f in facets.values()) or not 1<=active_facets<=len(facets)<=8:raise ValueError('complete declared facets, bounded support family')
    choices=[]
    for i in sorted(facets):
        f=facets[i];vers=[]
        for pole in range(3):
            for level in range(2):
                a=np.zeros(mapping.ticks);t,v=f[pole];a[t]+=v
                if level:t,v=f[3];a[t]+=v
                vers.append(a)
        choices.append(np.asarray(vers))
    ids=np.array(tuple(product(range(6),repeat=active_facets)),dtype=np.int64)
    peak=0.;n=0
    for subset in combinations(range(len(choices)),active_facets):
        v=sum((choices[i][ids[:,j]] for j,i in enumerate(subset)))
        ratio=np.max(v,axis=1)/np.sum(v,axis=1);peak=max(peak,float(ratio.max()));n+=len(ratio)
    return peak,n
