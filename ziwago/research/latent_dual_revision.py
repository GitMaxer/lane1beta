"""Research-only exact, bounded dual Gram revision over native archived rows."""
from __future__ import annotations
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256

class LatentDualRevision:
    def __init__(self,archive,sources,labels,classes,*,chunk=8,ridge=.1,max_rows=4096,gram_index=None,grouped_reader=False):
        if (len(sources)!=archive.shape[0] or len(set(sources))!=len(sources) or len(labels)!=len(sources)
            or type(classes) is not int or classes<1 or any(type(i) is not int or not 0<=i<classes for i in labels)
            or type(chunk) is not int or chunk<1 or type(max_rows) is not int or max_rows<1 or not math.isfinite(ridge) or ridge<=0):raise ValueError("invalid latent dual owner")
        self.archive=archive;self.sources=tuple(sources);self.labels=tuple(labels);self.classes=classes;self.binding=archive.archive_sha256
        self.gram_index=gram_index;self.grouped_reader=bool(grouped_reader)
        if gram_index is not None and (gram_index.archive is not archive or gram_index.binding!=self.binding):raise ValueError("unbound code index")
        self.chunk=chunk;self.ridge=ridge;self.max_rows=max_rows;self.width=archive.shape[1]*2+1
        self.k=torch.empty(0,0,dtype=torch.float64);self.active={};self.used=set();self.decoded_rows=0;self.peak_design_bytes=0;self.decode_calls=0
    def sha256(self):
        return data_sha256(dict(binding=self.binding,sources=self.sources,labels=self.labels,classes=self.classes,ridge=self.ridge,k=self.k,active=tuple(self.active.items()),used=tuple(sorted(self.used))))
    def receipt(self,i):
        if type(i) is not int or not 0<=i<len(self.sources):raise ValueError("invalid source row")
        return data_sha256((self.binding,i,self.sources[i],self.labels[i]))
    def _rowblock(self,ids):
        if self.archive.archive_sha256!=self.binding:raise ValueError("stale archive")
        out=torch.empty(len(ids),self.width,dtype=torch.float64)
        if self.grouped_reader:
            from .latent_grouped_reader import gather_rows
            c,l=gather_rows(self.archive,ids,expected_sha256=self.binding);out[:,:-1]=torch.cat((c,l),1).double();out[:,-1]=1.
            self.decoded_rows+=len(ids);self.decode_calls+=1;return out
        for j,i in enumerate(ids):
            c,l=self.archive.restore_slice(i,i+1);self.decode_calls+=1
            out[j,:-1]=torch.cat((c,l),1)[0].double();out[j,-1]=1.
        self.decoded_rows+=len(ids);return out
    def _chunks(self,ids):
        for i in range(0,len(ids),self.chunk):yield i,ids[i:i+self.chunk]
    def _solve(self,k,ids):
        y=torch.nn.functional.one_hot(torch.tensor([self.labels[i] for i in ids]),self.classes).double()
        a=k+self.ridge*torch.eye(len(k),dtype=torch.float64)
        chol,info=torch.linalg.cholesky_ex(a)
        if bool(info.any()):raise ValueError("nonpositive dual ridge system")
        alpha=torch.cholesky_solve(y,chol);w=torch.zeros(self.width,self.classes,dtype=torch.float64)
        for i,block in self._chunks(ids):
            x=self._rowblock(block);self.peak_design_bytes=max(self.peak_design_bytes,x.numel()*8);w.add_(x.T@alpha[i:i+len(block)])
        if not bool(torch.isfinite(w).all()):raise ValueError("invalid dual solution")
        return w.float()
    @torch.no_grad()
    def revise(self,add=(),retract=(),*,expected_sha256):
        if expected_sha256!=self.sha256() or not (add or retract):raise ValueError("stale or empty revision")
        old=list(self.active);active=self.active.copy();used=self.used.copy()
        for i,r in retract:
            if active.get(i)!=r or self.receipt(i)!=r:raise ValueError("unbound original source")
            del active[i]
        kept=list(active);added=[]
        for i,r in add:
            if i in active or r in used or self.receipt(i)!=r:raise ValueError("duplicate or unbound source")
            active[i]=r;used.add(r);added.append(i)
        ids=list(active)
        if not ids or len(ids)>self.max_rows:raise ValueError("invalid active dual size")
        ix=torch.tensor([old.index(i) for i in kept],dtype=torch.int64)
        n=len(kept);k=torch.empty(len(ids),len(ids),dtype=torch.float64)
        if n:k[:n,:n]=self.k.index_select(0,ix).index_select(1,ix)
        # Reuse old-old block; only compute interactions involving new rows.
        if added and self.gram_index is not None:
            v=self.gram_index.gram(added,ids);k[n:,:]=v;k[:,n:]=v.T
        else:
            for i,block in self._chunks(added):
                x=self._rowblock(block);start=n+i
                for j,other in self._chunks(ids[:start+len(block)]):
                    z=self._rowblock(other);self.peak_design_bytes=max(self.peak_design_bytes,(x.numel()+z.numel())*8)
                    v=x@z.T;k[start:start+len(block),j:j+len(other)]=v;k[j:j+len(other),start:start+len(block)]=v.T
        w=self._solve(k,ids)
        self.k,self.active,self.used=k,active,used
        return w
    def solve(self):return self._solve(self.k,list(self.active))
    def report(self):
        return dict(active=len(self.active),gram_bytes=self.k.numel()*8,peak_design_bytes=self.peak_design_bytes,decoded_rows=self.decoded_rows,decode_calls=self.decode_calls,index_bytes=self.gram_index.index_bytes if self.gram_index is not None else 0)
