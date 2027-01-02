"""R27 detached joint source-cell and shared packed-model numeric bounds."""
from __future__ import annotations
from dataclasses import dataclass,field
import struct,time
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.prepared_facet_metric import _validate
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.contrastive_orientation import ContrastiveOrientation
from ..goa_orange_integration.round_progressive_directed import replay_rounds
from ..goa_orange_geometry.progressive_model_precision import Planes,D

EPS=np.finfo(np.float64).eps
FACES=D//2

def up(x):return np.nextafter(x,np.inf)
def down(x):return np.nextafter(x,-np.inf)
def sum_up(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim<1 or np.any(a<0.)or not np.isfinite(a).all():raise ValueError('finite nonnegative uncertainty contributions')
    z=np.zeros(a.shape[:-1],dtype=np.float64)
    for j in range(a.shape[-1]):z=up(z+a[...,j])
    return z

@dataclass(frozen=True)
class CombinedBounds:
    lower:tuple
    upper:tuple
    shared_gap_lower:tuple
    winner:int|None
    independent_winner:int|None
    possible:tuple
    model_credit:tuple
    cell_credit:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class JointSourceModelResult:
    status:str
    winner:int|None
    independent_winner:int|None
    possible:tuple
    lower:tuple
    upper:tuple
    shared_gap_lower:tuple
    center_lower:tuple
    center_upper:tuple
    tiers:tuple
    depths:tuple
    codes:tuple
    model_wire:bytes
    cell_round_wire:bytes
    actions:tuple
    cell_bits:int
    cell_final_wire_bytes:int
    cell_rounds:int
    model_rounds:int
    unique_model_read_bytes:int
    repeated_model_decode_bytes:int
    resident_model_bytes:int
    center_evaluations:int
    pair_evaluations:int
    total_cpu_ms:float
    model_decode_cpu_ms:float
    bounds_cpu_ms:float
    producer_cpu_ms:float
    decision_cpu_ms:float
    initial_cell_packets:tuple
    initial_cell_bits:int
    initial_cell_wire_bytes:int
    transport_bytes:int
    transport_plus_final_archive_bytes:int
    online_cpu_ms:float
    initial_cell_encode_cpu_ms:float
    initial_cell_decode_cpu_ms:float
    cell_round_encode_cpu_ms:float
    cell_round_decode_cpu_ms:float
    model_command_cpu_ms:float
    irreducible_missing_witness:bool
    witness_pairs:tuple
    witness_best_vertices:tuple
    witness_worst_vertices:tuple
    witness_checks:int
    witness_partial_max:int
    witness_center_evaluations:int
    witness_pair_evaluations:int
    witness_hypothetical_packet_bytes:int
    witness_local_numeric_bytes:int
    witness_cpu_ms:float
    witness_negative_gates:int
    witness_positive_gates:int
    witness_fallback_gates:int
    witness_geometry_setup_cpu_ms:float
    witness_geometry_review_bytes:int
    witness_geometry_array_bytes:int
    witness_current_pairs:tuple
    witness_excluded_rows:int
    witness_context_bytes:int
    witness_context_cpu_ms:float
    witness_best_points:tuple
    witness_interior_locations:tuple
    witness_interior_attempts:int
    witness_interior_checks:int
    witness_interior_proofs:int
    witness_interior_improved_facets:int
    witness_interior_logical_bytes:int
    witness_interior_cpu_ms:float
    witness_reused_center_rows:int
    witness_recomputed_center_rows:int
    witness_reuse_retained_bytes:int
    witness_reuse_integrity_bytes:int
    witness_reuse_retention_cpu_ms:float
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def center_model(theta,source_view,target_view):
    return ContrastiveOrientation('cross_full',source_view,target_view,D,tuple(map(float,theta)),0.,0,True)

def coordinate_box(prepared,cells):
    """Conservative normalized coordinate box of admitted source triangle."""
    m=np.asarray(tuple(map(float,prepared.mean))).reshape(FACES,2);s=np.asarray(tuple(map(float,prepared.scale))).reshape(FACES,2)
    yerr=up(np.asarray(tuple(map(float,prepared.yerr))).reshape(FACES,2))
    v=(np.stack([c.vertices for c in cells])@_SIMPLEX-m[None,:,None,:])/s[None,:,None,:]
    lo=v.min(axis=2);hi=v.max(axis=2);sizes=np.maximum(abs(lo),abs(hi))
    err=up(up(2*yerr[None])+up(128*EPS*np.maximum(1.,sizes)))
    lo=down(lo-err).reshape(len(cells),D);hi=up(hi+err).reshape(len(cells),D)
    if not np.isfinite(np.r_[lo.ravel(),hi.ravel()]).all()or (lo>hi).any()or np.max(abs(np.r_[lo.ravel(),hi.ravel()]))>1e6:raise ValueError('unsupported normalized cell extent')
    return lo,hi

def square_box(lo,hi):
    s0=lo*lo;s1=hi*hi
    lower=np.where((lo<=0.)&(hi>=0.),0.,np.maximum(0.,down(np.minimum(s0,s1))))
    upper=up(np.maximum(s0,s1))
    return lower,upper

def combined_bounds(x,theta,rad,max_ref,center_lower,center_upper,facet_width,lo,hi,available):
    """Shared coefficient uncertainty on all ordered target score gaps.

    gap[j,i] lower bounds full-reference score_j - score_i, over both
    source-cell contents and model radius. No full hidden model/points.
    """
    x=np.asarray(x,np.float64);theta=np.asarray(theta,np.float64);rad=np.asarray(rad,np.float64)
    L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);n=len(L)
    lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64);avail=np.asarray(available)
    fw=np.asarray(facet_width,np.float64)
    if not 1<=n<=256 or x.shape!=(D,)or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or lo.shape!=(n,D)or hi.shape!=(n,D)or H.shape!=(n,)or fw.shape!=(n,FACES)or avail.shape!=(n,)or avail.dtype!=np.bool_:
        raise ValueError('bounded compatible joint uncertainty arrays')
    if not np.isfinite(np.r_[x,theta,rad,max_ref,L,H,lo.ravel(),hi.ravel(),fw.ravel()]).all()or (rad<0).any()or (fw<0).any()or (L>H).any()or (lo>hi).any()or max(np.max(abs(x)),np.max(abs(theta)),np.max(abs(lo)),np.max(abs(hi)),float(max_ref))>1e6 or not 0<=max_ref<=1e6:raise ValueError('unsupported finite uncertainty operands')
    x1=float(sum_up(abs(x)));B=np.maximum(abs(lo),abs(hi));sqlo,sqhi=square_box(lo,hi)
    # Upper coordinate difference of any two admitted normalized cells.
    dlo=down(lo[:,None,:]-hi[None,:,:]);dhi=up(hi[:,None,:]-lo[None,:,:]);diff=np.maximum(abs(dlo),abs(dhi))
    qlo=down(sqlo[:,None,:]-sqhi[None,:,:]);qhi=up(sqhi[:,None,:]-sqlo[None,:,:]);sqdiff=np.maximum(abs(qlo),abs(qhi))
    c=up(up(up(2*x1)*diff)*rad[:-1]);c=up(c/D)
    cp=up(up(sum_up(sqdiff)*rad[-1])/D)
    C=np.concatenate((c,cp[...,None]),axis=-1)
    # Independent magnitudes remain a strong separate interval control.
    indc=up(up(up(2*x1)*B)*rad[:-1]);indc=up(indc/D)
    indp=up(up(sum_up(sqhi)*rad[-1])/D)
    ind=up(sum_up(indc)+indp)
    feature=up(up(up(up(2*x1)*sum_up(B))+sum_up(sqhi))/D)
    pair_feature=up(feature[:,None]+feature[None,:])
    # GEO41 finite-operand coefficient decode guard plus conservative
    # original full-reference finite FP64 score operation margin.
    gcoef=float(up(max(1.,float(np.max(abs(theta))),float(max_ref))*2**-40))
    ops=32+8*D*D;gamma=float(up((ops*EPS)/(1-ops*EPS)))
    def guard(f,pair=False):
        z=up(gcoef*f);r=up(gamma*np.maximum(1.,up(max_ref*f)))
        return up(up(z+up((2. if pair else 1.)*r))+2**-100)
    E=up(sum_up(C)+guard(pair_feature,True));IE=up(ind+guard(feature))
    lower=down(L-IE);upper=up(H+IE)
    gap=down(down(L[:,None]-H[None,:])-E)
    # Independent combined intervals are an additional safe baseline.
    gap=np.maximum(gap,down(lower[:,None]-upper[None,:]))
    valid=avail[:,None]&avail[None,:];gap=np.where(valid,gap,-np.inf);np.fill_diagonal(gap,-np.inf)
    possible=tuple(map(int,np.flatnonzero(~np.any(gap>0.,axis=1))))
    win=[]
    if avail.all():
        for i in range(n):
            outside=np.arange(n)!=i
            if np.all(gap[outside,i]>0.):win.append(i)
    if len(win)>1:raise RuntimeError('contradictory strict certificates')
    winner=win[0]if win else None
    best=int(np.argmin(upper))
    independent=best if avail.all()and np.all(upper[best]<lower[np.arange(n)!=best])else None
    # Current ambiguity-only model credit (heuristic, never authority).
    active=[i for i in possible if avail[i]];credit=np.zeros(D+1)
    if active:
        lead=min(active,key=lambda i:(upper[i],i));other=[i for i in active if i!=lead and gap[i,lead]<=0.]
        if other:credit=np.max(C[other,lead],axis=0)
    # Model-radius contribution of current source coordinate span:
    # useful scale for comparing source refinement with model refinement.
    span=up(hi-lo);sqspan=up(sqhi-sqlo)
    width=up(up(up(2*x1)*span)*rad[:-1]);width=up(width+up(sqspan*rad[-1]));width=up(width/D)
    cell=up(fw+sum_up(width.reshape(n,FACES,2)))
    if not np.isfinite(np.r_[lower,upper,credit,cell.ravel()]).all()or not np.isfinite(gap[valid&~np.eye(n,dtype=bool)]).all():raise ValueError('unbounded combined score certificate')
    return CombinedBounds(tuple(map(float,lower)),tuple(map(float,upper)),tuple(tuple(map(float,v))for v in gap),winner,independent,possible,
        tuple(map(float,credit)),tuple(tuple(map(float,v))for v in cell))

class TriangleProducer:
    """Only explicit requested child prefixes expose actual observed facets."""
    def __init__(self,points,available=None):
        p=np.asarray(points,np.float64)
        if p.ndim!=3 or not 1<=len(p)<=256 or p.shape[1:]!=(FACES,3):raise ValueError('explicit bounded producer simplex inventory')
        known,_=_validate(p);avail=np.ones(len(p),bool)if available is None else np.asarray(available)
        if avail.shape!=(len(p),)or avail.dtype!=np.bool_:raise ValueError('explicit candidate availability')
        self._points=np.where(avail[:,None,None],p,np.nan);self.known=known&avail[:,None];self.available=avail.copy()
        for a in (self._points,self.known,self.available):a.flags.writeable=False
    def reveal(self,requests,depths,codes,max_depth):
        if not requests or len(requests)>64 or len(set(requests))!=len(requests):raise ValueError('bounded unique source request round')
        ci=np.asarray([i for i,j in requests],int);fi=np.asarray([j for i,j in requests],int)
        if np.any(ci<0)or np.any(ci>=len(self.known))or np.any(fi<0)or np.any(fi>=FACES)or not self.known[ci,fi].all()or np.any(depths[ci,fi]>=max_depth):raise ValueError('unavailable source facet refinement')
        nd=depths[ci,fi]+1;revealed=triangular_envelope(self._points[ci,fi],nd,engine='vectorized');words=[]
        for i,j,k,code in zip(ci,fi,nd,revealed.codes,strict=True):
            if code>>2!=codes[i,j]:raise ValueError('non-nested source triangle prefix')
            words.append((int(i)<<8)|(int(j)<<2)|(code&3))
        return struct.pack('!H',len(words))+struct.pack('!'+'H'*len(words),*words)
    def bulk(self,depth):
        return tuple(encode_triangle_wire(triangular_envelope(p,np.where(k,depth,0).astype(np.int64),engine='vectorized'))for p,k in zip(self._points,self.known))

def apply_cell_round(wire,requests,depths,codes,max_depth):
    if type(wire)is not bytes or len(wire)<2:raise ValueError('complete cell round required')
    n=struct.unpack_from('!H',wire)[0]
    if n!=len(requests)or not 1<=n<=64 or len(wire)!=2+2*n or len(set(requests))!=n:raise ValueError('cell round request mismatch')
    words=struct.unpack_from('!'+'H'*n,wire,2)
    parsed=tuple((w>>8,(w>>2)&63)for w in words)
    if parsed!=requests or any(not 0<=i<len(depths)or not 0<=j<depths.shape[1]or depths[i,j]>=max_depth for i,j in parsed):raise ValueError('unexpected source round records')
    for (i,j),w in zip(parsed,words):depths[i,j]+=1;codes[i,j]=codes[i,j]*4+(w&3)

def model_round_wire(columns):
    if not 1<=len(columns)<=D+1 or len(set(columns))!=len(columns)or any(type(i)is not int or not 0<=i<=D for i in columns):raise ValueError('bounded model plane request')
    return bytes((len(columns),*columns))

def apply_model_round(wire,columns,tiers):
    if type(wire)is not bytes or len(wire)<2 or wire[0]!=len(columns)or tuple(wire[1:])!=columns or len(set(columns))!=len(columns)or any(not 0<=i<=D or tiers[i]>=16 for i in columns):raise ValueError('unexpected model plane records')
    tiers[list(columns)]+=4

def replay_model_wire(wire,initial=8):
    if type(wire)is not bytes or initial not in (8,12,16):raise ValueError('bounded model wire')
    tiers=np.full(D+1,initial,int);i=0
    while i<len(wire):
        n=wire[i]
        if not 1<=n<=D+1 or i+1+n>len(wire):raise ValueError('truncated model round')
        part=wire[i:i+1+n];apply_model_round(part,tuple(part[1:]),tiers);i+=1+n
    return tiers

def replay_hybrid_cells(initial_packets,wire,n,d=FACES,max_depth=16):
    """Exact compact-prefix + round replay, no source authority."""
    if type(initial_packets)is not tuple or type(wire)is not bytes or not 1<=n<=256 or not 1<=d<=64 or not 1<=max_depth<=16:raise ValueError('bounded hybrid source wire')
    depths=np.zeros((n,d),int);codes=np.zeros_like(depths)
    if initial_packets:
        if len(initial_packets)!=n or any(type(p)is not bytes for p in initial_packets):raise ValueError('explicit initial candidate packet inventory')
        for i,p in enumerate(initial_packets):
            c=decode_triangle_wire(p,engine='vectorized')
            if len(c.depths)!=d or max(c.depths)>max_depth:raise ValueError('invalid initial source prefix')
            depths[i]=c.depths;codes[i]=c.codes
    pos=0;rounds=0
    while pos<len(wire):
        if pos+2>len(wire):raise ValueError('truncated hybrid source round')
        count=struct.unpack_from('!H',wire,pos)[0];end=pos+2+2*count
        if not 1<=count<=64 or end>len(wire):raise ValueError('bounded complete hybrid round')
        part=wire[pos:end];words=struct.unpack_from('!'+'H'*count,part,2)
        requests=tuple((w>>8,(w>>2)&63)for w in words)
        apply_cell_round(part,requests,depths,codes,max_depth)
        pos=end;rounds+=1
    return depths,codes,rounds

class _State:
    def __init__(self,x,mean,scale,planes,source,target,initial,n,available,initial_cells=None):
        if type(planes)is not Planes or source==target:raise ValueError('typed detached model')
        self.x=np.asarray(x,np.float64);self.mean=np.asarray(mean,np.float64);self.scale=np.asarray(scale,np.float64);self.planes=planes;self.source=source;self.target=target
        self.tiers=np.full(D+1,initial,int);self.available=available
        self.depths=np.zeros((n,FACES),int);self.codes=np.zeros_like(self.depths)
        self.cells=[TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized')for _ in range(n)]if initial_cells is None else list(initial_cells)
        if initial_cells is not None:
            for i,c in enumerate(self.cells):self.depths[i]=c.depths;self.codes[i]=c.codes
        self.L=np.empty(n);self.H=np.empty(n);self.width=np.empty((n,FACES));self.lo=np.empty((n,D));self.hi=np.empty((n,D))
        self.model_decode_bytes=0;self.model_decode_cpu=0.;self.bounds_cpu=0.;self.center_evaluations=0;self.pair_evaluations=0
        self.decode()
        self.refresh(tuple(range(n)))
    def decode(self):
        t=time.process_time_ns();self.theta,self.rad=self.planes.decode(self.tiers);self.model_decode_bytes+=self.planes.read_bytes(self.tiers);self.model_decode_cpu+=(time.process_time_ns()-t)/1e6
        t=time.process_time_ns();self.prepared=PreparedDirectedScore(center_model(self.theta,self.source,self.target),self.x,self.mean,self.scale);self.bounds_cpu+=(time.process_time_ns()-t)/1e6
    def refresh(self,affected):
        t=time.process_time_ns();affected=tuple(map(int,affected));cells=tuple(self.cells[i]for i in affected)
        b=fast_bounds(self.prepared,cells);lo,hi=coordinate_box(self.prepared,cells)
        ii=list(affected);self.L[ii]=b.lower;self.H[ii]=b.upper;self.width[ii]=b.facet_width;self.lo[ii]=lo;self.hi[ii]=hi;self.center_evaluations+=len(ii)
        self.bounds=combined_bounds(self.x,self.theta,self.rad,self.planes.max_ref,self.L,self.H,self.width,self.lo,self.hi,self.available)
        self.pair_evaluations+=len(self.L)**2;self.bounds_cpu+=(time.process_time_ns()-t)/1e6

def _best_choice(scores,eligible,limit):
    ids=np.flatnonzero(eligible.ravel())
    if not len(ids):return np.empty(0,int),0.
    sel=ids[np.argsort(-scores.ravel()[ids],kind='stable')[:min(limit,len(ids))]]
    return sel,float(np.sum(scores.ravel()[sel]))

def run_joint_source_model(x,mean,scale,planes,producer,*,source_view,target_view,budget_bits,policy='joint',bulk_depth=4,coarse_depth=0,max_depth=16,round_width=8,model_width=3,witness_policy='none',witness_engine='square'):
    """Explicit local numeric reading only; no source/readout authority."""
    if type(producer)is not TriangleProducer or policy not in ('bulk16','fixed16','fixed8','joint')or type(budget_bits)is not int or not 0<=budget_bits<=len(producer.known)*FACES*2*max_depth or type(max_depth)is not int or not 1<=max_depth<=16 or type(round_width)is not int or not 1<=round_width<=64 or type(model_width)is not int or not 1<=model_width<=D+1:
        raise ValueError('bounded joint precision policy')
    if policy=='bulk16'and (type(bulk_depth)is not int or not 0<=bulk_depth<=max_depth or 2*bulk_depth*int(producer.known.sum())>budget_bits):raise ValueError('bulk cell quota')
    if type(coarse_depth)is not int or not 0<=coarse_depth<=max_depth or (policy=='bulk16'and coarse_depth)or 2*coarse_depth*int(producer.known.sum())>budget_bits:raise ValueError('coarse initial cell quota')
    if witness_engine not in ('square','cross','gated','gated_reuse','gated_exclusion','gated_interior','gated_interior_reuse'):raise ValueError('explicit witness engine')
    if witness_policy not in ('none','initial','periodic4')or (policy=='bulk16'and witness_policy!='none'):raise ValueError('explicit optional missing witness policy')
    start=time.process_time_ns();n=len(producer.known);initial=16 if policy in ('bulk16','fixed16')else 8
    modelwire=bytearray();cellwire=bytearray();actions=[];bits=cellrounds=modelrounds=0;producer_cpu=decision_cpu=0.;initial_cells=None;packets=()
    initial_encode=initial_decode=round_encode=round_decode=model_cmd_cpu=0.
    depth=bulk_depth if policy=='bulk16'else coarse_depth if producer.available.all()else 0
    if policy=='bulk16'or depth:
        t=time.process_time_ns();packets=producer.bulk(depth);initial_encode=(time.process_time_ns()-t)/1e6
        t=time.process_time_ns();initial_cells=[decode_triangle_wire(w,engine='vectorized')for w in packets];initial_decode=(time.process_time_ns()-t)/1e6
        producer_cpu+=initial_encode+initial_decode
    st=_State(x,mean,scale,planes,source_view,target_view,initial,n,producer.available,initial_cells)
    bits=initial_bits=int(2*st.depths.sum())
    witness=None;wchecks=wpartial=wcenter=wpairs=wpack=wlocal=0;wcpu=0.;wneg=wpos=wfall=0;wsetup=0.;wreview=wgeom=wexcluded=wctxbytes=0;wctxcpu=0.;wiattempt=wicheck=wiproof=wifacet=wibytes=0;wicpu=0.;wrrows=wrcrows=wrbytes=wrintegrity=0;wrcpu=0.
    enabled=witness_policy!='none'and producer.available.all()and not producer.known.all()
    def check_witness():
        nonlocal witness,wchecks,wpartial,wcenter,wpairs,wpack,wlocal,wcpu,wneg,wpos,wfall,wsetup,wreview,wgeom,wexcluded,wctxbytes,wctxcpu,wiattempt,wicheck,wiproof,wifacet,wibytes,wicpu,wrrows,wrcrows,wrbytes,wrintegrity,wrcpu
        from .missing_ambiguity_witness import prove_irreducible
        startw=time.process_time_ns()
        ctx=None
        if witness_engine in ('gated_exclusion','gated_interior','gated_interior_reuse') and 2<=len(st.cells)<=128 and not np.any(st.rad>1e6):
            from .current_exclusion_witness import make_current_exclusions
            ct=time.process_time_ns()
            c=make_current_exclusions(st.bounds,st.prepared,st.x,st.theta,st.rad,planes.max_ref,(st.depths,st.codes),producer.known,producer.available,st.source,st.target)
            ctx=(c,st.source,st.target);wctxcpu+=(time.process_time_ns()-ct)/1e6
        z=prove_irreducible(st.prepared,st.x,st.theta,st.rad,planes.max_ref,tuple(st.cells),producer.known,producer.available,engine=witness_engine,current_prefix=(st.depths,st.codes),current_context=ctx)
        wcpu+=(time.process_time_ns()-startw)/1e6;wchecks+=1;wpartial=max(wpartial,len(z.pairs))
        wcenter+=z.center_evaluations;wpairs+=z.pair_evaluations;wpack+=z.hypothetical_packet_bytes;wlocal+=z.local_numeric_bytes
        wrrows+=z.reused_center_rows;wrcrows+=z.recomputed_center_rows;wrbytes+=z.reuse_retained_bytes;wrintegrity+=z.reuse_integrity_bytes;wrcpu+=z.reuse_retention_cpu_ms
        wiattempt+=z.interior_attempts;wicheck+=z.interior_checks;wiproof+=z.interior_proofs;wifacet+=z.interior_improved_facets;wibytes+=z.interior_logical_bytes;wicpu+=z.interior_cpu_ms
        wexcluded+=z.excluded_rows;wctxbytes+=z.context_bytes;wctxcpu+=z.context_verify_cpu_ms
        wsetup+=z.geometry_setup_cpu_ms;wreview+=z.geometry_review_bytes;wgeom+=z.geometry_array_bytes
        wneg+=int(z.gate=='negative');wpos+=int(z.gate=='positive');wfall+=int(z.gate=='fallback')
        if z.certified:witness=z
    if enabled and st.bounds.winner is None:check_witness()
    if policy!='bulk16'and producer.available.all():
        while st.bounds.winner is None and witness is None:
            t=time.process_time_ns();remaining=(budget_bits-bits)//2
            active=np.zeros(n,bool);active[list(st.bounds.possible)]=True
            eligible=producer.known&(st.depths<max_depth)&active[:,None]
            scores=.5*np.asarray(st.bounds.cell_credit)
            ids,cc=_best_choice(scores,eligible,min(round_width,max(0,remaining)))if remaining>0 else(np.empty(0,int),0.)
            cells=tuple((int(i),int(j))for i,j in zip(*np.unravel_index(ids,st.depths.shape)))if len(ids)else()
            model_ids=np.empty(0,int);mc=0.
            if policy=='joint':
                # Successive GEO41 radius scales 128 -> 8 -> .5.
                model_scores=np.asarray(st.bounds.model_credit)*.9375
                model_ids,mc=_best_choice(model_scores,st.tiers<16,model_width)
            cols=tuple(map(int,model_ids))
            cval=cc/(2+2*len(cells))if cells else -1.
            mval=mc/(1+7*len(cols))if cols else -1.  # 6 plane bytes +1 command per chunk
            if not cells and not cols:decision_cpu+=(time.process_time_ns()-t)/1e6;break
            choose_model=bool(cols and (not cells or mval>cval))
            decision_cpu+=(time.process_time_ns()-t)/1e6
            if choose_model:
                actions.append(('model',cols));t=time.process_time_ns();wire=model_round_wire(cols);apply_model_round(wire,cols,st.tiers);modelwire.extend(wire);modelrounds+=1;model_cmd_cpu+=(time.process_time_ns()-t)/1e6
                st.decode();st.refresh(tuple(range(n)))
            else:
                actions.append(('cell',cells));t=time.process_time_ns();wire=producer.reveal(cells,st.depths,st.codes,max_depth);enc=(time.process_time_ns()-t)/1e6;round_encode+=enc
                t=time.process_time_ns();apply_cell_round(wire,cells,st.depths,st.codes,max_depth);dec=(time.process_time_ns()-t)/1e6;round_decode+=dec;producer_cpu+=enc+dec
                cellwire.extend(wire);bits+=2*len(cells);cellrounds+=1
                affected=tuple(sorted({i for i,j in cells}))
                for i in affected:st.cells[i]=TriangleEnvelope(tuple(map(int,st.depths[i])),tuple(map(int,st.codes[i])),engine='vectorized')
                st.refresh(affected)
            if enabled and witness_policy=='periodic4'and len(actions)%4==0 and st.bounds.winner is None:check_witness()
    b=st.bounds;online=(time.process_time_ns()-start)/1e6;finalwire=sum(len(encode_triangle_wire(c))for c in st.cells)
    initial_wire=sum(map(len,packets));transport=planes.read_bytes(st.tiers)+len(modelwire)+len(cellwire)+initial_wire
    with_archive=transport if packets and not cellwire else transport+finalwire
    total=(time.process_time_ns()-start)/1e6
    status='unavailable_candidate'if not producer.available.all()else'irreducible_missing_cell_ambiguity'if witness is not None else'numeric_certificate_only'if b.winner is not None else'candidate_set_only'
    return JointSourceModelResult(status,b.winner,b.independent_winner,b.possible,b.lower,b.upper,b.shared_gap_lower,tuple(map(float,st.L)),tuple(map(float,st.H)),tuple(map(int,st.tiers)),
      tuple(tuple(map(int,v))for v in st.depths),tuple(tuple(map(int,v))for v in st.codes),bytes(modelwire),bytes(cellwire),tuple(actions),bits,finalwire,cellrounds,modelrounds,
      planes.read_bytes(st.tiers),st.model_decode_bytes,planes.bytes,st.center_evaluations,st.pair_evaluations,total,st.model_decode_cpu,st.bounds_cpu,producer_cpu,decision_cpu,packets,initial_bits,initial_wire,transport,with_archive,online,initial_encode,initial_decode,round_encode,round_decode,model_cmd_cpu,witness is not None,
      witness.pairs if witness else(),witness.best_vertices if witness else(),witness.worst_vertices if witness else(),wchecks,wpartial,wcenter,wpairs,wpack,wlocal,wcpu,wneg,wpos,wfall,wsetup,wreview,wgeom,witness.current_pairs if witness else(),wexcluded,wctxbytes,wctxcpu,witness.best_points if witness else(),witness.interior_locations if witness else(),wiattempt,wicheck,wiproof,wifacet,wibytes,wicpu,wrrows,wrcrows,wrbytes,wrintegrity,wrcpu)
