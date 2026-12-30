"""Small bounded GF(64) RS×Hadamard histogram recovery, explicit error budget."""
import itertools
from collections import Counter
import numpy as np
from bent_walsh import multiplication_table
from hadamard_pointer import fwht
from osc_recognition import require

Q=64;K=3;MAX_ID=Q**K

class RSHistogram:
    def __init__(self,vocab=50257):
        require(type(vocab)is int and 1<=vocab<=MAX_ID,'bounded explicit pointer namespace')
        self.vocab=vocab;self.t=multiplication_table(6).astype(np.uint8)
        self.x=np.arange(Q,dtype=np.uint8);self.x2=self.t[self.x,self.x]
        self.inv=np.zeros(Q,dtype=np.uint8)
        for i in range(1,Q):self.inv[i]=int(np.flatnonzero(self.t[i]==1)[0])
    def coeff(self,ids):
        a=np.asarray(ids,dtype=np.int64)
        require(a.ndim==1 and np.all((0<=a)&(a<self.vocab)),'valid pointer namespace')
        return (a&63).astype(np.uint8),((a>>6)&63).astype(np.uint8),((a>>12)&63).astype(np.uint8)
    def symbols(self,ids,rows=None):
        a,b,c=self.coeff(ids)
        r=self.x if rows is None else np.asarray(rows,dtype=np.uint8)
        return a[:,None]^self.t[b[:,None],r[None,:]]^self.t[c[:,None],self.x2[r][None,:]]
    def histogram(self,items):
        require(type(items)is dict and items and all(type(k)is int and type(v)is int and 0<v<=32767 for k,v in items.items()) and sum(items.values())<=32767,'bounded exact integer multiset')
        sy=self.symbols(list(items));h=np.zeros((Q,Q),np.int32)
        for z,count in zip(sy,items.values()):h[self.x,z]+=count
        return h
    def trace(self,items):
        return fwht(self.histogram(items)).astype(np.int16)
    def hist_from_trace(self,trace,count,rounding=False):
        require(type(trace)is np.ndarray and trace.shape==(Q,Q)and trace.dtype in(np.int16,np.int32) and type(count)is int and 0<count<=32767,'bounded exact count and trace')
        z=fwht(trace.astype(np.int32))
        h=np.rint(z/Q).astype(np.int32)if rounding else z//Q
        valid=np.all((h>=0)&(h<=count),axis=1)&(h.sum(axis=1)==count)
        if not rounding:valid &= np.all(z%Q==0,axis=1)
        return h,valid
    def inverse_matrix(self,rows):
        # GF Gaussian elimination, Vandermonde nonsingular for distinct rows.
        z=np.zeros((K,2*K),np.uint8)
        for j,r in enumerate(rows):z[j,:3]=[1,r,self.x2[r]];z[j,K+j]=1
        for i in range(K):
            ix=next(j for j in range(i,K)if z[j,i]!=0)
            z[[i,ix]]=z[[ix,i]]
            z[i]=self.t[self.inv[z[i,i]],z[i]]
            for j in range(K):
                if j!=i:z[j]^=self.t[z[j,i],z[i]]
        return z[:,K:]
    def candidates(self,h,valid,s):
        rows=np.flatnonzero(valid)
        # Disjoint triples, low positive occupancy for efficient enumeration.
        rows=sorted(map(int,rows),key=lambda r:(np.count_nonzero(h[r]),r))
        require(len(rows)>=K*(s+1),'enough disjoint witness triples')
        found=set();enumerated=0
        for i in range(s+1):
            rr=rows[K*i:K*(i+1)]
            sy=[np.flatnonzero(h[r]>0).astype(np.uint8)for r in rr]
            inv=self.inverse_matrix(rr)
            v=np.meshgrid(*sy,indexing='ij')
            coeff=[]
            for j in range(K):
                c=self.t[inv[j,0],v[0]]^self.t[inv[j,1],v[1]]^self.t[inv[j,2],v[2]]
                coeff.append(c.astype(np.int64))
            ids=(coeff[0]|(coeff[1]<<6)|(coeff[2]<<12)).ravel()
            found.update(map(int,ids[ids<self.vocab]));enumerated+=len(ids)
        return np.array(sorted(found),np.int64),enumerated
    def recover(self,h,valid,count,u,s,*,scan=False):
        require(type(h)is np.ndarray and h.shape==(Q,Q)and np.issubdtype(h.dtype,np.integer)and type(valid)is np.ndarray and valid.dtype==bool and valid.shape==(Q,)and type(count)is int and 0<count<=32767 and type(u)is int and 1<=u<=count and type(s)is int and 0<=s<16,'bounded declared histogram/error contract')
        n=int(valid.sum())
        require(np.all(h[valid]>=0)and np.all(h[valid]<=count)and np.all(h[valid].sum(axis=1)==count),'exact valid histogram row total')
        require(n>2*u+2*s,'declared RS distinct-load/error bound')
        require(n>=K*(s+1),'declared interpolation witness coverage')
        if scan:ids=np.arange(self.vocab,dtype=np.int64);enumerated=len(ids)
        else:ids,enumerated=self.candidates(h,valid,s)
        rows=np.flatnonzero(valid);decoded={}
        for start in range(0,len(ids),4096):
            sub=ids[start:start+4096];values=h[rows[None,:],self.symbols(sub,rows)]
            keep=np.count_nonzero(values,axis=1)>=n-s
            if np.any(keep):
                # s bad undercounts may precede the first exact isolated clean slot.
                vals=np.partition(values[keep],s,axis=1)[:,s]
                for i,v in zip(sub[keep],vals):
                    require(0<int(v)<=count,'positive recovered multiplicity')
                    decoded[int(i)]=int(v)
        require(0<len(decoded)<=u and sum(decoded.values())==count,'exact decoded load/count')
        reconstructed=self.histogram(decoded)
        bad=np.count_nonzero(np.any(reconstructed[valid]!=h[valid],axis=1))
        require(bad<=s,'reconstructed histograms within declared valid-row errors')
        return decoded,dict(candidates=len(ids),enumerated=enumerated,valid=n,mismatched=int(bad))
