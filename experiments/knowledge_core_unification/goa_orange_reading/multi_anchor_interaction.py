"""R21 bounded exact multi-anchor envelope; all state is serialized-call-local."""
from __future__ import annotations
from dataclasses import dataclass
import time
from .repeated_interaction import (RepeatedInteractionSession,SequenceItem,SequenceItemStats,
    SequenceBatch,ANCHOR_METADATA_BYTES,_ids,_anchor_cos,build_anchor_block,delta_query)
from .reading import _ordered
from ziwago.memory.native_knowledge_core import integer

@dataclass(frozen=True,eq=False)
class MultiAnchorBatch:
    items:tuple
    anchor_retained_bytes:int
    validation_cpu_ms:float
    qualification_censuses:int
    qualification_mode:str
    qualification_cpu_ms:float
    qualification_source_bytes:int
    anchor_builds:int
    anchor_evictions:int
    effective_capacity:int
    refresh_indices:tuple
    probe_query_bytes:int
    probe_query_interactions:int
    refresh_probe_cpu_ms:float
    anchor_write_bytes:int

class MultiAnchorInteractionSession(RepeatedInteractionSession):
    """Minimum of conservative bounds from actual immutable source snapshots.

    No learned threshold, approximate final score or retained state beyond
    the batch. Refresh never widens the actual current request's scope.
    """
    def __init__(self,bank,*,max_anchor_bytes,max_anchors=2):
        super().__init__(bank,max_anchor_bytes=max_anchor_bytes)
        self.max_anchors=integer(max_anchors,1)
        if self.max_anchors not in (2,4):raise ValueError('explicit 2 or 4 anchor policy')

    def _scan_anchor(self,ctx,pages):
        q,ids,pairs,calls=self._queries(ctx,bool(pages));payload=0;blocks={};slices=self.bank.layout.slices
        if pages:
            for i in ids:
                sl=slices[i];rows=tuple(p.payload[sl]for p in pages)
                b=build_anchor_block(i,q[i],rows);blocks[i]=b;payload+=sum(v.nbytes for v in rows)
            del rows
        admitted=[]
        for j,p in enumerate(pages):
            fs=[0.]*3;ps=[0.]*3
            for i in ids:
                b=blocks[i];v=_anchor_cos(b.raw_dot32[j],b.query_norm32,b.norm32[j])
                if i<3:fs[i]=v
                else:ps[i-3]=v
            score=sum([fs[i]for i in ctx.active]+[ps[k]for k in pairs])/len(ids)
            if score>=ctx.threshold:admitted.append((score,ctx.weights[p.zone],p,tuple(fs),tuple(ps)))
        admitted.sort(key=_ordered);truncated=ctx.limit is not None and len(admitted)>ctx.limit
        if ctx.limit is not None:admitted=admitted[:ctx.limit]
        receipt=self._issue(ctx,admitted,len(pages),len(pages)*len(ctx.active),len(pages)*len(pairs),payload,calls,len(pages)if pairs else 0,0,0,truncated)
        return receipt,blocks,payload

    def _novelty(self,ctx,anchors):
        # This preliminary decision is read-only and touches query vectors,
        # not source rows. Account all repeated query transforms explicitly.
        q,ids,pairs,calls=self._queries(ctx,True);n=[];bytes_=0
        for b in anchors:
            n.append(max(delta_query(b[i],q[i]).relative_delta for i in ids))
            bytes_+=sum(b[i].query_bytes+q[i].nbytes for i in ids)
        return min(n),bytes_,calls

    def read_sequence(self,requests,*,grouped_qualification=False):
        if type(grouped_qualification)is not bool:raise ValueError('typed qualification mode')
        st=time.process_time_ns();self._guard();reqs=tuple(requests)
        if not reqs:raise ValueError('nonempty explicit query sequence required')
        ctxs=tuple(self._context(r)for r in reqs);first=ctxs[0]
        if any(not set(c.active)<=set(first.active)or not set(c.selection)<=set(first.selection)for c in ctxs):raise ValueError('anchor does not cover later role/zone scope')
        pages=[];offsets=[]
        for z in sorted(first.selection):
            p=self._buckets.get(z,())
            if not p:continue
            a=len(pages);pages.extend(p);offsets.append((z,a,len(pages)))
        pages=tuple(pages);offsets=tuple(offsets);ids,_=_ids(first.active);slices=self.bank.layout.slices
        needed=sum(len(pages)*16+(slices[i].stop-slices[i].start)*4+ANCHOR_METADATA_BYTES for i in ids)if pages else 0
        if needed>self.max_anchor_bytes:raise MemoryError('explicit anchor numeric cap exceeded')
        capacity=min(self.max_anchors,self.max_anchor_bytes//needed)if needed else 1
        validation=(time.process_time_ns()-st)/1e6
        anchors=[];out=[];refreshes=[];evictions=probe_bytes=probe_calls=0;probe_cpu=0.;peak=0;prev_survival=0.;last_build=-100
        for j,ctx in enumerate(ctxs):
            st=time.process_time_ns();refresh=j==0;novelty=0.;item_probe_calls=0
            full=(set(ctx.active)==set(first.active)and set(ctx.selection)==set(first.selection))
            if (not refresh and capacity>1 and pages and full and len(ctxs)-j>=3 and
                    j-last_build>=2 and prev_survival>=.25):
                t=time.process_time_ns();novelty,pb,item_probe_calls=self._novelty(ctx,anchors);probe_cpu+=(time.process_time_ns()-t)/1e6;probe_bytes+=pb;probe_calls+=item_probe_calls
                refresh=novelty>=.65
            if refresh:
                if len(anchors)==capacity:del anchors[0];evictions+=1
                receipt,block,payload=self._scan_anchor(ctx,pages)
                if sum(b.logical_bytes for b in block.values())!=needed:raise RuntimeError('anchor snapshot retained budget mismatch')
                anchors.append(block);del block
                peak=max(peak,len(anchors)*needed)
                if peak>self.max_anchor_bytes:raise RuntimeError('anchor cap exceeded')
                refreshes.append(j);last_build=j
                local=qbytes=upper_bytes=0;delta=novelty;exact=len(pages)
                # Build is an exact exhaustive scan, not evidence that
                # screening survival is high. Reset refresh trigger.
                prev_survival=0.
            else:
                receipt,local,qbytes,delta,exact,upper_bytes=self._subsequent(ctx,pages,offsets,tuple(anchors))
                payload=0;prev_survival=exact/max(receipt.counts.eligible_pages,1)
            score_cpu=(time.process_time_ns()-st)/1e6;qual_cpu=0.;qual_bytes=0
            if not grouped_qualification:
                st=time.process_time_ns();self.qualify_result(receipt,activation=ctx.request.activation);qual_cpu=(time.process_time_ns()-st)/1e6;qual_bytes=sum(h.page.payload.nbytes for h in receipt.hits)
            out.append(SequenceItem(receipt,SequenceItemStats(refresh,payload,local,qbytes,delta,exact,upper_bytes,score_cpu,qual_cpu,qual_bytes)))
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
        return MultiAnchorBatch(tuple(out),peak,validation,qcount,'grouped'if grouped_qualification else'per_item',
            qused,qbytes,len(refreshes),evictions,capacity,tuple(refreshes),probe_bytes,probe_calls,probe_cpu,len(refreshes)*needed)
