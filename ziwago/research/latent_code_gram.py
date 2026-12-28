"""Authenticated native count/latency integer postings, direct exact float64 Gram."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from .native_count_latency_archive import decode_latency

class LatentCodeGram:
    def __init__(self,archive,*,chunk=16,max_index_bytes=16*1024*1024):
        if archive._digest()!=archive.archive_sha256 or archive.count._digest()!=archive.count.archive_sha256:raise ValueError("archive mismatch")
        if type(chunk) is not int or chunk<1:raise ValueError("invalid code chunk")
        self.archive=archive;self.binding=archive.archive_sha256;self.shape=archive.shape;self.n=archive.n
        n,d=self.shape;rows=[[] for _ in range(d)];counts=[[] for _ in range(d)];codes=[[] for _ in range(d)];nnz=0
        dt=np.dtype("u1" if self.n<=255 else "<u2");rowbytes=archive.count.group//8;stride=n*rowbytes
        for start in range(0,n,chunk):
            end=min(n,start+chunk);a=np.zeros((end-start,d//archive.count.group,archive.count.group),dtype=np.uint16);pos=0
            for g,w in enumerate(archive.count.widths):
                for b in range(w):
                    p=np.frombuffer(archive.count.payload[pos+start*rowbytes:pos+end*rowbytes],dtype=np.uint8).reshape(end-start,rowbytes);pos+=stride
                    a[:,g,:]|=np.unpackbits(p,axis=-1,count=archive.count.group,bitorder="little").astype(np.uint16)<<b
            if pos!=len(archive.count.payload) or a.max()>self.n:raise ValueError("invalid native integer counts")
            a=a.reshape(end-start,d);ri,ci=np.nonzero(a);lo=int(archive.offsets[start]);hi=int(archive.offsets[end]);lc=np.frombuffer(archive.payload[lo*dt.itemsize:hi*dt.itemsize],dtype=dt)
            if len(ri)!=len(lc) or np.any(lc==0) or np.any(lc>self.n):raise ValueError("invalid conditional code presence")
            nnz+=len(ri)
            if nnz*8+4*(d+1)>max_index_bytes:raise ValueError("code posting budget exceeded")
            for c in np.unique(ci):
                ix=ci==c;rows[c].append((ri[ix]+start).astype("<u4"));counts[c].append(a[ri[ix],c].astype("<u2"));codes[c].append(lc[ix].astype("<u2"))
        self.offsets=np.zeros(d+1,dtype="<u4");all_rows=[];all_counts=[];all_codes=[]
        for c in range(d):
            if rows[c]:
                all_rows.extend(rows[c]);all_counts.extend(counts[c]);all_codes.extend(codes[c])
            self.offsets[c+1]=self.offsets[c]+sum(len(r) for r in rows[c])
        self.rows=np.concatenate(all_rows) if all_rows else np.empty(0,dtype="<u4")
        self.counts=np.concatenate(all_counts) if all_counts else np.empty(0,dtype="<u2")
        self.codes=np.concatenate(all_codes) if all_codes else np.empty(0,dtype="<u2")
        self.ct=(torch.arange(self.n+1,dtype=torch.float32)/self.n).double().numpy()
        self.lt=decode_latency(torch.arange(self.n+1,dtype=torch.float32)/self.n,self.n).double().numpy()
        self.index_bytes=sum(t.nbytes for t in (self.offsets,self.rows,self.counts,self.codes));self.max_build_code_bytes=min(chunk,n)*d*2
        self.index_sha256=self._digest()
        for t in (self.offsets,self.rows,self.counts,self.codes,self.ct,self.lt):t.setflags(write=False)
    def _digest(self):
        h=hashlib.sha256(bytes.fromhex(self.binding))
        for t in (self.offsets,self.rows,self.counts,self.codes,self.ct,self.lt):h.update(t.tobytes())
        return h.hexdigest()
    def gram(self,left,right,*,gram_budget_bytes=64*1024*1024,pair_budget_bytes=65536):
        if self.archive.archive_sha256!=self.binding or self.archive._digest()!=self.binding or self.archive.count._digest()!=self.archive.count.archive_sha256 or self._digest()!=self.index_sha256:raise ValueError("stale archive or index")
        n,d=self.shape
        if not left or not right or len(set(left))!=len(left) or len(set(right))!=len(right) or any(type(i) is not int or i<0 or i>=n for i in (*left,*right)) or len(left)*len(right)*8>gram_budget_bytes or pair_budget_bytes<32:raise ValueError("invalid or over-budget Gram")
        lm=np.full(n,-1,dtype=np.int64);rm=lm.copy();lm[np.asarray(left)]=np.arange(len(left));rm[np.asarray(right)]=np.arange(len(right))
        out=np.ones((len(left),len(right)),dtype=np.float64);pairs=pair_budget_bytes//32;block=max(1,int(pairs**.5))
        for c in range(d):
            lo,hi=int(self.offsets[c]),int(self.offsets[c+1]);rows=self.rows[lo:hi];ll=lm[rows];rr=rm[rows];a=ll>=0;b=rr>=0
            if not a.any() or not b.any():continue
            i=ll[a];j=rr[b];x=self.ct[self.counts[lo:hi][a]];y=self.ct[self.counts[lo:hi][b]];u=self.lt[self.codes[lo:hi][a]];v=self.lt[self.codes[lo:hi][b]]
            for r in range(0,len(i),block):
                for s in range(0,len(j),block):
                    z=np.outer(x[r:r+block],y[s:s+block])+np.outer(u[r:r+block],v[s:s+block])
                    out[np.ix_(i[r:r+block],j[s:s+block])]+=z
        return torch.from_numpy(out)
