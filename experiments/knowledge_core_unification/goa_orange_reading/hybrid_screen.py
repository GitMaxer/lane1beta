"""R10: canonical-only prepared upper screen + exact native lazy interactions.

Reuse existing R04 singleton matrices to bound a multi-role C score. Never
prepare or approximate CountSketch pair arrays; remaining possible winners
are rescored in original FP32 role/pair sum order using the native operator.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .role_screen import PreparedRoleSession,role_bounds,slice_role
from .slab import authorized_runs,run_weights
from .reading import LocalResonance,ReadCounts,ReadResult,_cos,_ordered
from ziwago.memory.native_knowledge_core import ROLES,PAIRS,integer,number


@dataclass(frozen=True)
class HybridStats:
    prepared_array_bytes: int
    build_source_bytes: int
    local_matrix_bytes_read: int
    promotion_bytes_total: int
    promotion_peak_bytes: int
    pages_screened: int
    pages_exact_roles: int
    pages_fully_scored: int
    max_role_cos_error_bound: float
    matrix_calls: int = 0


@dataclass(frozen=True,eq=False)
class HybridRead:
    receipt: ReadResult
    stats: HybridStats


class HybridScreenSession(PreparedRoleSession):
    """Optional multi-role ranking on existing canonical role preparations.

    This is distinct from R09's independent role top-k batch. C/ZAP and the
    final native full score are unchanged. Only the exact rank's impossible
    candidates can be removed by approximate-role upper bounds; all remaining
    interaction cosines are the original source payload/native CountSketch.
    """
    def read_hybrid_C(self,screens,code,activation,*,chart=None,delta=None,
                      phase_roles=ROLES,zones=None,threshold=.2,limit=2,adaptive_order=False):
        screens=tuple(screens)
        if not 1<=len(screens)<=3:raise ValueError('one to three distinct prepared canonical roles')
        for p in screens:self._screen_guard(p)
        if type(adaptive_order) is not bool:raise ValueError('adaptive interaction order flag')
        active=tuple(p.role for p in screens)
        if len(set(active))!=len(active):raise ValueError('duplicate prepared role')
        threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        ctx=self._read_context(code,activation,chart,delta,phase_roles,zones);sel=ctx.selection;weights=ctx.weights
        if any(not set(sel)<=set(p.zones) for p in screens):raise ValueError('prepared canonical roles do not cover selected zones')
        pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active);total=len(active)+len(pairs);slices=self.bank.layout.slices
        q={i:ctx.oriented.fields[i] for i in active};qn={i:np.linalg.norm(q[i]) for i in active};maps=[{b.zone:b for b in p.blocks} for p in screens]
        pages=[];ranks=[];ws=[];rows=pth=local=promotion=promotion_peak=0;maxerr=0.
        if all(p.slab is not None and p.offsets==screens[0].offsets for p in screens):
            runs=((screens[0].slab.pages[run[0][1]:run[-1][2]],tuple(slice_role(p.slab,run[0][1],run[-1][2]) for p in screens),run_weights(run,weights)) for run in authorized_runs(screens[0].offsets,sel))
        else:
            def per_zone():
                for z in sel:
                    ps=self._buckets.get(z,())
                    if not ps:continue
                    blocks=tuple(mp.get(z) for mp in maps)
                    if any(b is None or b.pages is not ps for b in blocks):raise RuntimeError('prepared role source census changed')
                    yield ps,blocks,np.full(len(ps),weights[z])
            runs=per_zone()
        matrix_calls=0
        for ps,blocks,w in runs:
            rows+=len(ps);upper=np.zeros(len(ps),dtype=np.float64)
            for i,b in zip(active,blocks):
                matrix_calls+=1
                _,_,u,err=role_bounds(b,q[i]);upper+=u;local+=b.logical_bytes;maxerr=max(maxerr,float(err.max(initial=0.)))
                if b.storage in ('int16','int8'):
                    pb=b.matrix.size*4;promotion+=pb;promotion_peak=max(promotion_peak,pb)
            # Missing pair cosines can contribute at most one each. Strict
            # rounding margin preserves native ties at the source boundary.
            upper=np.minimum(1.,(upper+len(pairs))/total+8e-15);keep=np.flatnonzero(upper>=threshold);pth+=len(ps)-len(keep)
            pages.extend(ps[int(i)] for i in keep);ranks.append(np.nextafter(upper[keep]*w[keep],np.inf));ws.append(w[keep])
        rank=np.concatenate(ranks) if ranks else np.empty(0,dtype=np.float64);wvals=np.concatenate(ws) if ws else np.empty(0,dtype=np.float64)
        order=np.argsort(-rank,kind='stable') if limit is not None else np.arange(len(rank));admitted=[];rank_pruned=role_rows=rread=iread=payload=refined=fully=0;truncated=False;qpair={};pair_norm={}
        def prunable(u,w):
            nonlocal pth,rank_pruned,truncated
            if u<threshold:pth+=1;return True
            if limit is not None and len(admitted)>=limit and u*w < admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=1;truncated=True;return True
            return False
        def pair_score(page,k):
            nonlocal iread,payload
            if k not in qpair:
                i,j=PAIRS[k];qpair[k]=self.bank.operator.pair(q[i],q[j],k);pair_norm[k]=np.linalg.norm(qpair[k])
            v=page.payload[slices[k+3]];iread+=1;payload+=v.nbytes
            return _cos(qpair[k],v,pair_norm[k])
        for pos,ix in enumerate(order):
            if limit is not None and len(admitted)>=limit and rank[ix]<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=len(order)-pos;truncated=True;break
            p=pages[ix];w=float(wvals[ix]);fs=[0.]*3;ps=[0.]*3;role_rows+=1
            for i in active:
                v=p.payload[slices[i]];fs[i]=_cos(q[i],v,qn[i]);rread+=1;payload+=v.nbytes
            known=sum(fs[i] for i in active)
            if prunable((known+len(pairs))/total+4e-15,w):continue
            if pairs:refined+=1
            porder=(sorted(pairs,key=lambda k:(-(1.-fs[PAIRS[k][0]]*fs[PAIRS[k][1]])/(slices[k+3].stop-slices[k+3].start),k)) if adaptive_order else pairs)
            for j,k in enumerate(porder):
                ps[k]=pair_score(p,k)
                if j+1<len(pairs) and prunable((known+sum(ps[v] for v in pairs)+len(pairs)-j-1)/total+4e-15,w):break
            else:
                fully+=1;score=sum([fs[i] for i in active]+[ps[k] for k in pairs])/total
                if score<threshold:continue
                admitted.append((score,w,p,tuple(fs),tuple(ps)))
                if limit is not None:
                    admitted.sort(key=_ordered)
                    if len(admitted)>limit:admitted.pop();truncated=True
        if limit is None:admitted.sort(key=_ordered)
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w) for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages) if first else 0,rows,rread,iread,payload,len(qpair),refined,pth,rank_pruned,int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1;covered=set(sel)==set(ctx.activation_zones);certificate=covered or self._unseen_certificate(sel,ctx.activation_zones,ctx.activation_weights,hits,limit)
        r=ReadResult(ctx.origin_sha,ctx.oriented_sha,ctx.orientation_sha,self.revision,ctx.activation_zones,ctx.activation_weights,sel,active,threshold,limit,hits,counts,covered and not truncated,not truncated,certificate,self._issuer,ctx.activation_pin)
        self._issued.add(r)
        return HybridRead(r,HybridStats(sum(p.logical_bytes for p in screens),sum(p.build_source_bytes for p in screens),local,promotion,promotion_peak,rows,role_rows,fully,maxerr,matrix_calls))
