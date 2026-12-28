"""Research-only frozen query-window dispatch; no caching between receipts."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .delta_posting_dht import DeltaPostingDHT
from .batched_delta_posting import _chunk
from .packed_dht_scan import pack

@dataclass(frozen=True)
class WindowDispatch:
    unique_ratio_cutoff: float
    minimum_batch_unique: int=1
    def __post_init__(self):
        if not math.isfinite(self.unique_ratio_cutoff) or not 0<=self.unique_ratio_cutoff<=1.01 or type(self.minimum_batch_unique) is not int or self.minimum_batch_unique<1:
            raise ValueError("invalid dispatch policy")
    def select(self,queries,unique):
        if type(queries) is not int or type(unique) is not int or not 0<=unique<=queries:
            raise ValueError("invalid query counts")
        return "batch" if queries and unique>=self.minimum_batch_unique and unique/queries>=self.unique_ratio_cutoff else "scalar"

def calibrate_source_dispatch(rows):
    """Fit on source per-window elapsed timings only; frozen reserve policy."""
    if not rows:raise ValueError("missing source window timing rows")
    candidates=[]
    for ratio in (0.,.125,.25,.375,.5,.75,1.,1.01):
        for minimum in (1,128,256,512):
            policy=WindowDispatch(ratio,minimum)
            ns=0
            for z in rows:
                arm=policy.select(z["query_count"],z["distinct_codes"])
                elapsed=z["method_ns"]["dedup" if arm=="batch" else "scalar_dedup"]
                if not math.isfinite(elapsed) or elapsed<0:raise ValueError("invalid timing")
                ns+=elapsed
            candidates.append((ns,ratio,minimum,policy))
    return min(candidates,key=lambda x:x[:3])[-1]

def retrieve_dispatched_window(index,queries,policy,*,top_k=5,chunk=32,max_workspace_bytes=16*1024*1024,max_queries=16384):
    if (type(index) is not DeltaPostingDHT or type(policy) is not WindowDispatch or type(top_k) is not int or top_k<1
        or type(chunk) is not int or chunk<1 or type(max_queries) is not int or max_queries<1 or type(max_workspace_bytes) is not int or max_workspace_bytes<1 or not index.fresh()):
        raise ValueError("invalid or stale dispatch")
    d,n,bl=index.geometry
    unique={};mapping=[]
    for q in queries:
        if len(mapping)>=max_queries or len(q)!=d:raise ValueError("query budget/geometry")
        for code in q:pack(code,n,bl)
        key=tuple(tuple(code) for code in q)
        if key not in unique:unique[key]=len(unique)
        mapping.append(unique[key])
    arm=policy.select(len(mapping),len(unique));work=list(unique)
    scratch=chunk*index.capacity*64+chunk*d*n*16
    if arm=="batch" and scratch>max_workspace_bytes:
        arm="scalar" # explicit bounded scratch fallback, exact same scorer
    if arm=="batch":
        result=[]
        for lo in range(0,len(work),chunk):result.extend(_chunk(index,work[lo:lo+chunk],top_k))
    else:result=[index.retrieve(q,top_k) for q in work]
    if not index.fresh():raise ValueError("owner changed during dispatch")
    out=[{k:list(v) if isinstance(v,list) else v for k,v in result[i].items()} for i in mapping]
    return out,dict(method=arm,queries=len(mapping),unique=len(unique),numeric_workspace_bound=scratch if arm=="batch" else 0,execution_permitted=False)
