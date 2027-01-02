"""R20: exact call-local previous native dot delta upper certificate."""
from __future__ import annotations
from dataclasses import dataclass
import time,math
import numpy as np
from .reading import (LocalReadingSession,LocalPhaseChart,LocalResonance,ReadCounts,ReadResult,
                      _activation_pin,_cos,_ordered)
from .role_screen import _gamma,_frozen_typed
from .multi_screen import _upper_norm64
from .slab import authorized_runs,run_weights
from ziwago.memory.native_knowledge_core import ROLES,PAIRS,integer,number,frozen

U32=float(np.finfo(np.float32).eps)/2
U64=float(np.finfo(np.float64).eps)/2
TINY32=float(np.finfo(np.float32).tiny)
ANCHOR_METADATA_BYTES=16

@dataclass(frozen=True,eq=False)
class SequenceRequest:
    code:object
    activation:object
    chart:LocalPhaseChart|None=None
    delta:object=None
    phase_roles:tuple=ROLES
    active:tuple=(0,1,2)
    zones:tuple|None=None
    threshold:float=.2
    limit:int|None=2

@dataclass(frozen=True,eq=False)
class _RequestContext:
    request:SequenceRequest
    oriented:object
    shift_sha:str|None
    activation_pin:str
    active:tuple
    selection:tuple
    weights:dict
    threshold:float
    limit:int|None

@dataclass(frozen=True,eq=False)
class AnchorBlock:
    index:int
    query:np.ndarray
    query_norm32:object
    query_norm64:float
    raw_dot32:np.ndarray
    norm32:np.ndarray
    norm64:np.ndarray
    @property
    def array_bytes(self):return self.raw_dot32.nbytes+self.norm32.nbytes+self.norm64.nbytes
    @property
    def query_bytes(self):return self.query.nbytes+ANCHOR_METADATA_BYTES
    @property
    def logical_bytes(self):return self.array_bytes+self.query_bytes

@dataclass(frozen=True,eq=False)
class _DeltaQuery:
    anchor:AnchorBlock
    query:np.ndarray
    norm32:object
    norm64:float
    delta_upper:float
    relative_delta:float

@dataclass(frozen=True)
class SequenceItemStats:
    anchor_initialization:bool
    anchor_payload_bytes:int
    local_anchor_bytes_read:int
    query_delta_bytes_read:int
    max_relative_delta:float
    exact_role_rows:int
    candidate_upper_bytes:int
    score_cpu_ms:float
    qualification_cpu_ms:float
    qualification_source_bytes:int

@dataclass(frozen=True,eq=False)
class SequenceItem:
    receipt:ReadResult
    stats:SequenceItemStats

@dataclass(frozen=True,eq=False)
class SequenceBatch:
    items:tuple[SequenceItem,...]
    anchor_retained_bytes:int
    validation_cpu_ms:float
    qualification_censuses:int
    qualification_mode:str
    qualification_cpu_ms:float
    qualification_source_bytes:int

def _anchor_cos(dot,qn,pn):
    # Same scalar FP32 division/clipping as stock _cos. Only used to
    # produce the FIRST actual query's score from its own actual source scan.
    den=float(qn*pn)
    if den<=1e-12:return 0.
    v=dot/den
    return -1. if v< -1. else 1. if v>1. else float(v)

def _scalar_source_norm_upper(v,factor):
    """Same outward FP64 norm certificate with a scalar hot path.

    FP32 values promote exactly; FP64 dot of D squared source coordinates
    has conservative gamma_(2D+4) rounding allowance incl sqrt and a
    separate positive U64 margin. No FP64 underflow of squared FP32 values.
    """
    if v.dtype!=np.float32 or v.ndim!=1 or not 1<=v.size<=512:raise ValueError('unsupported source norm input')
    x=v.astype(np.float64);s=float(np.dot(x,x))
    if not math.isfinite(s)or s<0.:raise ValueError('unsafe source norm')
    n=math.nextafter(math.sqrt(s)*factor,math.inf)
    if n>1e6:raise ValueError('unsupported source norm/overflow')
    return n

def scalar_source_norm_upper(v):
    """Standalone checked scalar source norm upper, no caller-supplied bound."""
    v=np.asarray(v)
    return _scalar_source_norm_upper(v,1.+_gamma(2*v.size+4,U64)+16*U64)

def build_anchor_block(index,q,source_rows):
    """Actual native source dot scan; no matrix/approximate dot substitute."""
    q=np.asarray(q);d=q.size
    if q.dtype!=np.float32 or q.ndim!=1 or not 1<=d<=512:raise ValueError('unsupported CPU native anchor query')
    q64=float(_upper_norm64(q));qn=np.linalg.norm(q)
    if np.asarray(qn).dtype!=np.float32 or not np.isfinite(qn):raise ValueError('unsupported stock query norm dtype')
    dots=np.empty(len(source_rows),np.float32);n32=np.empty(len(source_rows),np.float32);n64=np.empty(len(source_rows),np.float64);factor=1.+_gamma(2*d+4,U64)+16*U64
    for i,p in enumerate(source_rows):
        if p.dtype!=np.float32 or p.shape!=q.shape:raise ValueError('unsupported native source block')
        n64[i]=_scalar_source_norm_upper(p,factor);pn=np.linalg.norm(p);dot=np.dot(q,p)
        if np.asarray(pn).dtype!=np.float32 or np.asarray(dot).dtype!=np.float32:raise ValueError('unsupported stock anchor dot/norm dtype')
        n32[i]=pn;dots[i]=dot
    if not np.isfinite(dots).all()or not np.isfinite(n32).all():raise ValueError('unsafe native anchor arithmetic')
    return AnchorBlock(index,frozen(q),qn,q64,frozen(dots),frozen(n32),_frozen_typed(n64,np.float64))

def delta_query(anchor,q):
    """Bound true raw coordinate change between actual stored FP32 vectors."""
    q=np.asarray(q)
    if q.dtype!=np.float32 or q.ndim!=1 or q.shape!=anchor.query.shape:raise ValueError('invalid native delta query')
    q64=float(_upper_norm64(q));qn=np.linalg.norm(q)
    if np.asarray(qn).dtype!=np.float32 or not np.isfinite(qn):raise ValueError('unsupported stock current norm dtype')
    d=q.astype(np.float64)-anchor.query.astype(np.float64)
    # Subtraction of widely separated FP32 magnitudes in FP64 is bounded
    # explicitly; half-scale permits delta norm up to twice input norm cap.
    dn=2.*float(_upper_norm64(d*.5))
    delta=float(np.nextafter((dn+2*U64*(q64+anchor.query_norm64))*(1.+16*U64),np.inf))
    if not np.isfinite(delta):raise ValueError('unsafe query delta bound')
    return _DeltaQuery(anchor,q,qn,q64,delta,delta/max(q64,anchor.query_norm64,1e-12))

def anchor_upper(anchor,ctx,a=0,e=None):
    """Conservative upper bound on CURRENT native FP32 cosine.

    Prior raw dot is exact stock *floating-point* output, not true real
    dot. Bound both prior/current original dot errors and real cue delta,
    reproduce NEW stock native norm product and zero cutoff, then bound
    native division. Never use as a final score after anchor initialization.
    """
    if not isinstance(ctx,_DeltaQuery)or ctx.anchor is not anchor:raise ValueError('anchor delta context mismatch')
    e=len(anchor.raw_dot32)if e is None else e
    if type(a)is not int or type(e)is not int or not 0<=a<=e<=len(anchor.raw_dot32):raise ValueError('invalid selected anchor row range')
    n32=anchor.norm32[a:e];den32=n32*ctx.norm32
    if den32.dtype!=np.float32 or not np.isfinite(den32).all():raise ValueError('unsafe new stock norm product')
    valid=den32>1e-12
    if not valid.any():return np.zeros(e-a,np.float64),n32.nbytes
    pn=anchor.norm64[a:e];d=anchor.query.size;g=_gamma(2*d+4,U32)
    product=pn*(anchor.query_norm64+ctx.norm64)
    if np.any(~np.isfinite(product))or np.any(product>1e30):raise ValueError('unsafe delta norm product')
    err=pn*ctx.delta_upper+g*product+8.*(2*d+4)*TINY32
    err=np.nextafter(err*(1.+64*U64)+64*U64*product,np.inf)
    den=np.where(valid,den32.astype(np.float64),1.);center=anchor.raw_dot32[a:e].astype(np.float64)/den;u=err/den
    upper=np.where(valid,np.nextafter(center+u+U32*(np.abs(center)+u)+64*U64*(np.abs(center)+u+1.),np.inf),0.)
    if not np.isfinite(upper).all():raise ValueError('unsafe native delta cosine interval')
    return np.clip(upper,-1.,1.),(e-a)*16

def _ids(active):
    pairs=tuple(k for k,(i,j)in enumerate(PAIRS)if i in active and j in active)
    return active+tuple(k+3 for k in pairs),pairs

class RepeatedInteractionSession(LocalReadingSession):
    """One explicit serialized sequence, call-local anchor only.

    Caller must serialize against writers, same as native local sessions.
    Each item is live-qualified here against its own actual activation.
    Receipts still must be source-current at any later consumer boundary.
    No anchor object or reusable prior score is returned.
    """
    def __init__(self,bank,*,max_anchor_bytes):
        super().__init__(bank);self.max_anchor_bytes=integer(max_anchor_bytes,1)
    def _context(self,r):
        if not isinstance(r,SequenceRequest):raise ValueError('explicit typed sequence request')
        weights=self._check(r.code,r.activation);threshold=number(r.threshold,-1,1)
        if r.limit is not None:integer(r.limit,1)
        active=tuple(r.active)
        if not active or len(set(active))!=len(active)or any(type(i)is not int or i not in (0,1,2)for i in active):raise ValueError('nonempty typed role mask')
        sel=tuple(r.activation.zones)if r.zones is None else tuple(r.zones)
        if len(set(sel))!=len(sel)or any(type(z)is not int or z not in weights for z in sel):raise ValueError('sequence zones must be current ZAP subset')
        sel=tuple(z for z in r.activation.zones if z in sel);phase=tuple(r.phase_roles)
        if r.chart is None:
            if r.delta is not None:raise ValueError('missing phase chart')
            oriented=r.code;shift=None
        else:
            if not isinstance(r.chart,LocalPhaseChart)or r.delta is None:raise ValueError('phase chart and shift required')
            oriented=r.chart.orient(r.code,r.delta,phase);shift=r.chart.shift_fingerprint(r.delta,phase)
        return _RequestContext(r,oriented,shift,_activation_pin(r.activation),active,sel,weights,threshold,r.limit)
    def _queries(self,ctx,has_pages):
        ids,pairs=_ids(ctx.active);q={i:ctx.oriented.fields[i]for i in ctx.active};calls=0
        if has_pages:
            for k in pairs:
                i,j=PAIRS[k];q[k+3]=self.bank.operator.pair(q[i],q[j],k);calls+=1
        return q,ids,pairs,calls
    def _issue(self,ctx,admitted,rows,roles,pair_reads,payload,calls,refined,pth,prank,truncated):
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w)for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0;r=ctx.request;a=r.activation
        counts=ReadCounts(rows,len(self._pages)if first else 0,rows,roles,pair_reads,payload,calls,refined,pth,prank,int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1;covered=set(ctx.selection)==set(a.zones);cert=covered or self._unseen_certificate(ctx.selection,tuple(a.zones),tuple(a.weights),hits,ctx.limit)
        receipt=ReadResult(r.code.fingerprint,ctx.oriented.fingerprint,ctx.shift_sha,self.revision,tuple(a.zones),tuple(a.weights),ctx.selection,ctx.active,ctx.threshold,ctx.limit,hits,counts,covered and not truncated,not truncated,cert,self._issuer,ctx.activation_pin)
        self._issued.add(receipt);return receipt
    def read_sequence(self,requests,*,grouped_qualification=False):
        """Whole input scope validated before first source block scan.

        Optional same-actual-activation-pin grouped live qualification is
        within this serialized sequence only. Default per-item unchanged.
        """
        if type(grouped_qualification)is not bool:raise ValueError("typed qualification mode")
        start=time.process_time_ns();self._guard();reqs=tuple(requests)
        if not reqs:raise ValueError('nonempty explicit query sequence required')
        ctxs=tuple(self._context(r)for r in reqs);first=ctxs[0]
        if any(not set(c.active)<=set(first.active)or not set(c.selection)<=set(first.selection)for c in ctxs):raise ValueError('anchor does not cover later role/zone scope')
        pages=[];offsets=[]
        for z in sorted(first.selection):
            p=self._buckets.get(z,())
            if not p:continue
            a=len(pages);pages.extend(p);offsets.append((z,a,len(pages)))
        pages=tuple(pages);offsets=tuple(offsets);ids,_=_ids(first.active);slices=self.bank.layout.slices
        self._plan_batch_extra(ctxs,offsets)
        needed=sum(len(pages)*16+(slices[i].stop-slices[i].start)*4+ANCHOR_METADATA_BYTES for i in ids)if pages else 0
        extra=self._extra_anchor_bytes(offsets,ids)
        if needed+extra>self.max_anchor_bytes:raise MemoryError('explicit anchor numeric cap exceeded')
        validation=(time.process_time_ns()-start)/1e6;out=[];blocks={}
        st=time.process_time_ns()
        q,ids,pairs,calls=self._queries(first,bool(pages));payload=0
        if pages:
            for i in ids:
                sl=slices[i]
                # Tuple is references to currently selected immutable source
                # slices only, no retained full-payload duplicate.
                rows=tuple(p.payload[sl]for p in pages);b=build_anchor_block(i,q[i],rows);blocks[i]=b;payload+=sum(v.nbytes for v in rows)
            del rows
        if sum(b.logical_bytes for b in blocks.values())!=needed:raise RuntimeError('anchor retained budget mismatch')
        if self._prepare_anchor_extra(blocks,offsets)!=extra:raise RuntimeError('extra anchor retained budget mismatch')
        admitted=[]
        for j,p in enumerate(pages):
            fs=[0.]*3;ps=[0.]*3
            for i in ids:
                b=blocks[i];v=_anchor_cos(b.raw_dot32[j],b.query_norm32,b.norm32[j])
                if i<3:fs[i]=v
                else:ps[i-3]=v
            score=sum([fs[i]for i in first.active]+[ps[k]for k in pairs])/len(ids)
            if score>=first.threshold:admitted.append((score,first.weights[p.zone],p,tuple(fs),tuple(ps)))
        admitted.sort(key=_ordered);truncated=first.limit is not None and len(admitted)>first.limit
        if first.limit is not None:admitted=admitted[:first.limit]
        receipt=self._issue(first,admitted,len(pages),len(pages)*len(first.active),len(pages)*len(pairs),payload,calls,len(pages)if pairs else 0,0,0,truncated)
        score_cpu=(time.process_time_ns()-st)/1e6;qual_cpu=0.;qsource=0
        if not grouped_qualification:
            st=time.process_time_ns();self.qualify_result(receipt,activation=first.request.activation);qual_cpu=(time.process_time_ns()-st)/1e6;qsource=sum(h.page.payload.nbytes for h in receipt.hits)
        out.append(SequenceItem(receipt,SequenceItemStats(True,payload,0,0,0.,len(pages),0,score_cpu,qual_cpu,qsource)))
        for ctx in ctxs[1:]:
            st=time.process_time_ns();receipt,local,qbytes,delta,exact,upper_bytes=self._subsequent(ctx,pages,offsets,blocks)
            score_cpu=(time.process_time_ns()-st)/1e6;qual_cpu=0.;qsource=0
            if not grouped_qualification:
                st=time.process_time_ns();self.qualify_result(receipt,activation=ctx.request.activation);qual_cpu=(time.process_time_ns()-st)/1e6;qsource=sum(h.page.payload.nbytes for h in receipt.hits)
            out.append(SequenceItem(receipt,SequenceItemStats(False,0,local,qbytes,delta,exact,upper_bytes,score_cpu,qual_cpu,qsource)))
        if grouped_qualification:
            groups={}
            for ctx,item in zip(ctxs,out):
                if ctx.activation_pin not in groups:groups[ctx.activation_pin]=(ctx.request.activation,[])
                groups[ctx.activation_pin][1].append(item.receipt)
            qused=0.;qbytes=0
            for activation,receipts in groups.values():
                st=time.process_time_ns();self.qualify_results(*receipts,activation=activation);qused+=(time.process_time_ns()-st)/1e6
                unique={h.page.key:h.page for receipt in receipts for h in receipt.hits};qbytes+=sum(p.payload.nbytes for p in unique.values())
            qcount=len(groups)
        else:
            qused=sum(x.stats.qualification_cpu_ms for x in out);qbytes=sum(x.stats.qualification_source_bytes for x in out);qcount=len(out)
        self._guard()
        # Anchor arrays, vectors and context are not returned or stored on
        # self. Any later read_sequence must build a fresh source-current anchor.
        return SequenceBatch(tuple(out),needed+extra,validation,qcount,"grouped" if grouped_qualification else "per_item",qused,qbytes)
    def _plan_batch_extra(self,contexts,offsets):
        pass
    def _extra_anchor_bytes(self,offsets,ids):
        return 0
    def _prepare_anchor_extra(self,blocks,offsets):
        return 0
    def _selected_subruns(self,ctx,offsets,anchors,contexts):
        return tuple(authorized_runs(offsets,ctx.selection)),0,0
    def _observe_row_screen(self,a,e,upper,threshold):
        pass
    def _query_certificate(self,anchor,query):
        return delta_query(anchor,query)
    def _anchor_bound(self,anchor,context,a,e):
        return anchor_upper(anchor,context,a,e)
    def _subsequent(self,ctx,source_pages,offsets,blocks):
        has=any(z in ctx.selection for z,_,_ in offsets);query,ids,pairs,calls=self._queries(ctx,has);total=len(ids);slices=self.bank.layout.slices
        qnorm={i:np.linalg.norm(v)for i,v in query.items()}
        anchors=(blocks,) if isinstance(blocks,dict) else tuple(blocks)
        if not anchors:raise ValueError('at least one current anchor required')
        contexts=tuple({i:self._query_certificate(b[i],query[i])for i in ids}if has else {} for b in anchors)
        qbytes=sum(b[i].query_bytes for b,c in zip(anchors,contexts)for i in c)
        maxdelta=min(max((d.relative_delta for d in c.values()),default=0.)for c in contexts)
        pages=[];ranks=[];ws=[];pair_arrays=[]
        rows=sum(e-a for z,a,e in offsets if z in ctx.selection)
        runs,pth,local=self._selected_subruns(ctx,offsets,anchors,contexts)
        for run in runs:
            a,e=run[0][1],run[-1][2];ps=source_pages[a:e];w=run_weights(run,ctx.weights);upper=np.zeros(len(ps),np.float64);pair_uppers=[]
            for i in ids:
                u=None
                for b,c in zip(anchors,contexts):
                    ub,lb=self._anchor_bound(b[i],c[i],a,e);local+=lb
                    u=ub if u is None else np.minimum(u,ub)
                upper+=u
                if i>=3:pair_uppers.append(u)
            upper=np.minimum(1.,upper/total+8e-15);self._observe_row_screen(a,e,upper,ctx.threshold);keep=np.flatnonzero(upper>=ctx.threshold);pth+=len(ps)-len(keep)
            pages.extend(ps[int(i)]for i in keep);ranks.append(np.nextafter(upper[keep]*w[keep],np.inf));ws.append(w[keep])
            if pairs:pair_arrays.append(np.stack(pair_uppers,axis=1)[keep])
        rank=np.concatenate(ranks)if ranks else np.empty(0,np.float64);wvals=np.concatenate(ws)if ws else np.empty(0,np.float64);pair_upper_rows=np.concatenate(pair_arrays)if pair_arrays else np.empty((len(rank),len(pairs)))
        order=np.argsort(-rank,kind='stable')if ctx.limit is not None else np.arange(len(rank));admitted=[];rank_pruned=role_rows=rread=iread=payload=refined=0;truncated=False
        def prune(u,w):
            nonlocal pth,rank_pruned,truncated
            if u<ctx.threshold:pth+=1;return True
            if ctx.limit is not None and len(admitted)>=ctx.limit and u*w<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=1;truncated=True;return True
            return False
        for pos,ix in enumerate(order):
            if ctx.limit is not None and len(admitted)>=ctx.limit and rank[ix]<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=len(order)-pos;truncated=True;break
            p=pages[ix];w=float(wvals[ix]);fs=[0.]*3;ps=[0.]*3;role_rows+=1
            # Every subsequent actual final score uses ORIGINAL source data,
            # even if q exactly equals anchor. Prior raw dots never emit.
            for i in ctx.active:
                v=p.payload[slices[i]];fs[i]=_cos(query[i],v,qnorm[i]);payload+=v.nbytes;rread+=1
            known=sum(fs[i]for i in ctx.active);remaining={k:float(u)for k,u in zip(pairs,pair_upper_rows[ix])}
            if prune((known+sum(remaining.values()))/total+8e-15,w):continue
            if pairs:refined+=1
            for j,k in enumerate(pairs):
                v=p.payload[slices[k+3]];ps[k]=_cos(query[k+3],v,qnorm[k+3]);payload+=v.nbytes;iread+=1;remaining[k]=ps[k]
                if j+1<len(pairs)and prune((known+sum(remaining.values()))/total+8e-15,w):break
            else:
                score=sum([fs[i]for i in ctx.active]+[ps[k]for k in pairs])/total
                if score<ctx.threshold:continue
                admitted.append((score,w,p,tuple(fs),tuple(ps)))
                if ctx.limit is not None:
                    admitted.sort(key=_ordered)
                    if len(admitted)>ctx.limit:admitted.pop();truncated=True
        if ctx.limit is None:admitted.sort(key=_ordered)
        receipt=self._issue(ctx,admitted,rows,rread,iread,payload,calls,refined,pth,rank_pruned,truncated)
        return receipt,local,qbytes,maxdelta,role_rows,pair_upper_rows.nbytes
