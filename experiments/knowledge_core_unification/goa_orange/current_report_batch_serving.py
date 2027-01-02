"""Call-local exact current reported relation batch arithmetic.

Prepared integer data is private to one source-read operation, not a current
proof, persistent cache, or authority. HKB calls and raw pin reads unchanged.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .current_report_relation_atlas import (
    CurrentReportRelation,ReportRelationBatch,_scope,_pairs,_cost,_records,read_report_endpoint
)
from .current_report_availability import VALID
from .factorized_relation_atlas import _exp,_integer,_mean,HybridMaskedAtlas,ExemplarAtlas,DenseAtlas,FactorizedAtlas

@dataclass(frozen=True)
class PreparedReportBatch:
    result:ReportRelationBatch
    numeric_mode:str
    preparation_ms:float
    arithmetic_ms:float
    source_ms:float
    receipt_ms:float
    inventory_bytes:int
    logical_numeric_bytes:int
    distinct_pairs:int
    requested_pairs:int
    transient_numeric_upper_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

class _CurrentInventory:
    """Only created from the same call's explicit reads; never exported."""
    def __init__(self,reads,mode):
        self.by={k:{g:x for g,x,_ in r.values}for k,r in reads.items()if r.status in VALID}
        self.groups=tuple(sorted({g for v in self.by.values()for g in v}))
        self.contexts=tuple(sorted(self.by));self.gi={g:i for i,g in enumerate(self.groups)}
        self.d=next((len(x)for v in self.by.values()for x in v.values()),0)
        self.mode=mode;self.bytes=0;self.transient=0;self.masks={};self.values={};self.array=None;self.present=None
        if mode=='direct' or not self.d:return
        if mode in ('hybrid','dense','exemplar','factorized'):
            self.model={'hybrid':HybridMaskedAtlas,'dense':DenseAtlas,'exemplar':ExemplarAtlas,'factorized':FactorizedAtlas}[mode](_records(tuple(r for r in reads.values()if r.status in VALID),self.groups),1)
            self.bytes=self.model.model_bytes+self.model.mask_cache_bytes+self.model.manifest_bytes
            return
        coords=tuple(x for v in self.by.values()for x in v.values())
        self.exponents=tuple(max(_exp(x[j])for x in coords)for j in range(self.d))
        for c,v in self.by.items():
            self.masks[c]=sum(1<<self.gi[g]for g in v)
            self.values[c]={self.gi[g]:tuple(_integer(q,e)for q,e in zip(x,self.exponents,strict=True))for g,x in v.items()}
        if mode=='mask':
            self.ci={c:i for i,c in enumerate(self.contexts)};classes={}
            for i,g in enumerate(self.groups):
                pattern=sum(1<<self.ci[c]for c in self.contexts if self.masks[c]>>i&1)
                classes.setdefault(pattern,[]).append(i)
            self.classes=tuple((pattern,tuple(ids))for pattern,ids in sorted(classes.items()));self.class_sums={}
            for pattern,ids in self.classes:
                for c in self.contexts:
                    if pattern>>self.ci[c]&1:
                        self.class_sums[pattern,c]=tuple(sum(self.values[c][i][j]for i in ids)for j in range(self.d))
            self.bytes=8*self.d+len(self.classes)*((len(self.groups)+7)//8+(len(self.contexts)+7)//8)+sum(max(1,(abs(q).bit_length()+8)//8)for v in self.class_sums.values()for q in v)
            self.transient=sum(max(1,(abs(q).bit_length()+8)//8)for v in self.values.values()for x in v.values()for q in x)
            self.values={}
            return
        maxabs=max(abs(q)for v in self.values.values()for x in v.values()for q in x)
        # Exact safe signed-int64 bound across both endpoint sums and their
        # subtraction; otherwise use unbounded integers (never float sums).
        safe=2*len(self.groups)*maxabs<=(1<<63)-1
        self.bytes=8*self.d+sum((max(1,(abs(q).bit_length()+8)//8))for v in self.values.values()for x in v.values()for q in x)+len(self.contexts)*((len(self.groups)+7)//8)
        limb_bits=max(1,(((1<<63)-1)//max(1,2*len(self.groups))).bit_length()-1)
        limbs=1 if safe else max(1,(maxabs.bit_length()+limb_bits-1)//limb_bits)
        eligible=mode=='vector' or mode=='limb'
        # Bounded signed radix limbs retain exact integer sums even when a
        # whole-coordinate int64 scale is unsafe. Subnormal-spread stress
        # beyond four limbs takes unbounded Python integer fallback.
        if eligible and (safe or mode=='limb'and limbs<=4) and len(self.contexts)*len(self.groups)*(8*self.d*limbs+1)<=64*(1<<20):
            self.limbs=limbs;self.limb_bits=limb_bits
            self.array=np.zeros((len(self.contexts),len(self.groups),self.d,limbs),dtype=np.int64)
            self.present=np.zeros((len(self.contexts),len(self.groups)),dtype=np.bool_)
            self.ci={c:i for i,c in enumerate(self.contexts)}
            for c,v in self.values.items():
                for j,x in v.items():
                    if limbs==1:self.array[self.ci[c],j,:,0]=x
                    else:self.array[self.ci[c],j]=[[(-1 if q<0 else 1)*((abs(q)>>(k*limb_bits))&((1<<limb_bits)-1))for k in range(limbs)]for q in x]
                    self.present[self.ci[c],j]=True
            self.bytes+=self.array.nbytes+self.present.nbytes
            self.mode='vector_int64' if limbs==1 else'limb_int64'
        elif eligible:self.mode='integer_fallback'
    def means(self,pairs,min_groups):
        out={}
        if not pairs:return out
        if self.mode in ('hybrid','dense','exemplar','factorized'):
            for a,b in pairs:
                v=self.model.query(a,b,with_evidence=False);gs=tuple(self.groups[i]for i in v.actors)
                out[a,b]=(gs,v.displacement if len(gs)>=min_groups else())
            return out
        if self.mode=='mask':
            for a,b in pairs:
                bits=(1<<self.ci[a])|(1<<self.ci[b]);used=[(p,ids)for p,ids in self.classes if p&bits==bits]
                gs=tuple(self.groups[i]for i in sorted(i for _,ids in used for i in ids))
                z=_mean([sum(self.class_sums[p,b][j]-self.class_sums[p,a][j]for p,_ in used)for j in range(self.d)],len(gs),self.exponents)if len(gs)>=min_groups else()
                out[a,b]=(gs,z)
            return out
        if self.array is not None:
            # One batched operation over the explicitly requested pairs
            # only. Limit chunks to 16 pairs and target <=8 MiB per
            # dense transient operand (one maximal pair can exceed target).
            chunk=max(1,min(16,(8*(1<<20))//max(1,len(self.groups)*self.d*self.limbs*8)))
            self.transient=max(self.transient,min(chunk,len(pairs))*len(self.groups)*self.d*self.limbs*8*4+min(chunk,len(pairs))*len(self.groups)*3)
            for lo in range(0,len(pairs),chunk):
                sub=pairs[lo:lo+chunk];ia=np.asarray([self.ci[a]for a,b in sub]);ib=np.asarray([self.ci[b]for a,b in sub])
                joint=self.present[ia]&self.present[ib];sums=np.sum(np.where(joint[:,:,None,None],self.array[ib]-self.array[ia],0),axis=1,dtype=np.int64)
                for k,((a,b),m,z)in enumerate(zip(sub,joint,sums,strict=True)):
                    gs=tuple(self.groups[i]for i in np.flatnonzero(m))
                    exact=z[:,0] if self.limbs==1 else[sum(int(q)<<(k*self.limb_bits)for k,q in enumerate(row))for row in z]
                    out[a,b]=(gs,_mean(exact,len(gs),self.exponents)if len(gs)>=min_groups else())
            return out
        for a,b in pairs:
            if self.mode=='direct':
                gs=tuple(sorted(self.by[a].keys()&self.by[b].keys()))
                if len(gs)<min_groups:out[a,b]=(gs,());continue
                # Strong no-preparation direct comparator: only shared
                # actual groups, no artificial ObservedEndpoint re-hashing.
                vals=[(self.by[a][g],self.by[b][g])for g in gs]
                exponents=tuple(max(max(_exp(x[j]),_exp(y[j]))for x,y in vals)for j in range(self.d))
                z=_mean([sum(_integer(y[j],e)-_integer(x[j],e)for x,y in vals)for j,e in enumerate(exponents)],len(gs),exponents)
            else:
                ids=tuple(i for i in self.values[a]if self.masks[b]>>i&1)
                gs=tuple(sorted(self.groups[i]for i in ids))
                if len(gs)<min_groups:out[a,b]=(gs,());continue
                z=_mean([sum(self.values[b][i][j]-self.values[a][i][j]for i in ids)for j in range(self.d)],len(gs),self.exponents)
            out[a,b]=(gs,z)
        return out

def _receipt(a,b,reads,mean,min_groups):
    st=perf_counter();rr=reads[a],reads[b];common=_cost(rr)
    issue=next((r.status for r in rr if r.status not in VALID),None)
    if issue is not None:return CurrentReportRelation(issue,**common)
    x,y=(r.receipt for r in rr);bindings=(x.binding_sha,y.binding_sha);statuses=(x.source_status,y.source_status);disagree=(x.reported_value_disagreement,y.reported_value_disagreement)
    extras=dict(endpoint_bindings=bindings,aggregate_status=statuses,reported_value_disagreement=disagree)
    if not rr[0].values or not rr[1].values:return CurrentReportRelation('insufficient_complete_endpoints',**common,**extras)
    key=(a,b)if a<b else(b,a);groups,z=mean[key]
    if len(groups)<min_groups:return CurrentReportRelation('insufficient_shared_actual_groups',actual_groups=groups,**common,**extras,elapsed_ms=(perf_counter()-st)*1000)
    if a>b:z=tuple(-v for v in z)
    lx={g.group:g for g in x.groups};ly={g.group:g for g in y.groups};pins=tuple((g,lx[g].pins,ly[g].pins)for g in groups)
    payload=dict(version='goa.current-reported-relation.v1',left=a,right=b,bindings=bindings,groups=groups,pins=pins,displacement=z,source_status=statuses,disagreement=disagree)
    return CurrentReportRelation('reported_numeric_candidate_only',z,groups,pins,**extras,decision_sha=sha256(encode(payload)).hexdigest(),**common,elapsed_ms=(perf_counter()-st)*1000)

def _mode_for_reads(reads,pairs,min_groups):
    groups={k:{g for g,_,_ in r.values}for k,r in reads.items()if r.status in VALID}
    keys={tuple(sorted(p))for p in pairs};overlap=[len(groups[a]&groups[b])for a,b in keys if a in groups and b in groups]
    # Scalar conversion count proxy: prepare each endpoint once only when
    # repeated qualified intersections amortize the setup, independent of
    # numerical values and measured output quality.
    return 'integer'if sum(2*n for n in overlap if n>=min_groups)>sum(map(len,groups.values()))else'direct'

def serve_current_report_batches(body,namespace,requests,batches,*,min_groups=2,mode='auto',serialize_inventory=False):
    """Deduplicate union of declared pair batches within one operation.
    Never accept a prepared inventory in a later call. Every subsequent
    invocation starts from exact current HKB source pins.
    """
    t=perf_counter()
    def fail(status):return PreparedReportBatch(ReportRelationBatch(status),mode,0.,0.,0.,0.,0,0,0,0)
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return fail('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64 or mode not in ('auto','direct','integer','mask','vector','limb','hybrid','dense','exemplar','factorized')or type(serialize_inventory)is not bool:return fail('invalid_serving_policy')
    if type(batches)is not tuple or not 1<=len(batches)<=16:return fail('invalid_pair_batches')
    try:
        _scope(requests);by={v.context:v for v in requests}
        keys=tuple(sorted({k for batch in batches for k in _pairs(batch,by)}))
    except (ValueError,TypeError):return fail('incompatible_endpoint_inventory')
    pairs=tuple(p for batch in batches for p in batch)
    if len(pairs)>4096:return fail('pair_batch_budget')
    journal=len(body._journal);reads={k:read_report_endpoint(body,namespace,by[k],allow_unavailable=True)for k in keys};source_ms=(perf_counter()-t)*1000
    start=perf_counter()
    if len({g for r in reads.values()for g,_,_ in r.values})>4096:return PreparedReportBatch(ReportRelationBatch('actor_group_budget_refused',**_cost(tuple(reads.values()))),mode,0.,0.,source_ms,0.,0,0,0,len(pairs))
    inv=_CurrentInventory(reads,_mode_for_reads(reads,pairs,min_groups)if mode=='auto'else mode)
    # Optional actual canonical serialization of observed inventory for
    # accounting only. Never return bytes as a reusable current credential.
    wire=encode(dict(version='goa.current-report-call-inventory.v1',namespace=namespace,rows=tuple(dict(request=asdict(by[k])|{'packet':by[k].packet.hex()},status=r.status,receipt=asdict(r.receipt)if r.receipt else None,values=r.values)for k,r in sorted(reads.items()))))if serialize_inventory else b''
    prep=(perf_counter()-start)*1000
    valid=tuple(sorted({tuple(sorted((a,b)))for a,b in pairs if a in inv.by and b in inv.by and inv.by[a]and inv.by[b]}))
    start=perf_counter();means=inv.means(valid,min_groups);arith=(perf_counter()-start)*1000
    start=perf_counter();unique={p:_receipt(*p,reads,means,min_groups)for p in dict.fromkeys(pairs)}
    results=tuple((a,b,unique[a,b])for a,b in pairs);receipts=(perf_counter()-start)*1000
    if len(body._journal)!=journal:return PreparedReportBatch(ReportRelationBatch('group_or_owner_changed',**_cost(tuple(reads.values()))),inv.mode,prep,arith,source_ms,receipts,len(wire),inv.bytes,len(valid),len(pairs),inv.transient)
    result=ReportRelationBatch('reported_pair_batch_only',results,**_cost(tuple(reads.values())),elapsed_ms=(perf_counter()-t)*1000)
    return PreparedReportBatch(result,inv.mode,prep,arith,source_ms,receipts,len(wire),inv.bytes,len(valid),len(pairs),inv.transient)
