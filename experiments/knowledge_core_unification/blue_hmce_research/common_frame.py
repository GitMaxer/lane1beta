"""R5 source-only alignment of local measurement chart to canonical role/path."""
from dyad_binding import *
import base64

SEEDS=(5573,5581,5591)
VARIANTS=('stock','fixed_binding','signed_vsa','learned_global','learned_local','canonical_direct','aligned_orth','aligned_ridge','alignment_sham')
CAP=1.5

class CommonFrame(Binding):
    def __init__(self,seed):
        super().__init__(seed);self.align={};self.align_qual=[];self.align_bytes={}
    def canon(self,s):
        i,j,c,a,p,h0,h1,e0,e1,ctx=self.factors(s)
        return chart(unit(h0+h1),unit(h0-h1),ctx,unit(e0[self.pp[0]]*self.ps[0]+e1[self.pp[1]]*self.ps[1]))
    def snapshot(self):
        z=super().snapshot();z.update(alignment_qual=self.align_qual,alignment_maps=self.align_bytes,alignment_active_coefficients=sum(x.size for x in self.align.values()));return z
    def fit(self,fit,cal):
        super().fit(fit,cal)
        for ctx in (f'ctx{x}'for x in range(CONTEXTS)):
            for kind,sl in [('role',slice(20,40)),('path',slice(48,64))]:
                W,route=self._map(kind,ctx,True)
                if W is None:
                    self.align_qual.append(dict(key=f'{kind}/{ctx}',qualified=False,reason='no measured operator'));continue
                def collect(rows):
                    X=[];Y=[];groups=set();ids=[]
                    for s,q in rows:
                        i,j,c,a,p=s.witness()
                        if c!=ctx:continue
                        x=super(CommonFrame,self).encode(s,q,'learned_local','typed64')[0]
                        X.append(unit(x[sl]));Y.append(unit(self.canon(s)[sl]));groups.add(tuple(sorted((i,j))));ids.append(s.source_id)
                    return np.stack(X),np.stack(Y),len(groups),ids
                X,Y,nf,fs=collect(fit);U,V,nc,cs=collect(cal);identity=np.eye(X.shape[1]);baseline=self._error(U,V,identity)
                u,z,v=np.linalg.svd(X.T@Y,full_matrices=False);O=u@v;M=self._ridge(X,Y);u,z,v=np.linalg.svd(M,full_matrices=False);M=(u*np.minimum(z,CAP))@v
                for mode,T in [('orth',O),('ridge',M)]:
                    # Output chart normalizes each channel, so gate realized normalized prediction.
                    pred=np.stack([unit(x)for x in U@T]);err=float(np.mean(np.sum((pred-V)**2,axis=1)))
                    ok=nf>=8 and nc>=4 and err<=MAX_CAL_ERROR and baseline-err>=LOCAL_MIN_GAIN;key=f'{mode}/{kind}/{ctx}'
                    self.align_qual.append(dict(key=key,qualified=ok,fit_groups=nf,cal_groups=nc,fit_rows=len(X),cal_rows=len(U),fit_sources=fs,cal_sources=cs,baseline_error=baseline,cal_error=err,coefficients=T.size,operator_norm=float(np.linalg.norm(T,2))))
                    if ok:self.align[key]=T;self.align_bytes[key]=dict(shape=list(T.shape),sha256=fsha(T),b64=base64.b64encode(np.asarray(T,dtype='<f8').tobytes()).decode())
        return self.snapshot()
    def encode(self,s,q,variant,space):
        if variant in ('stock','fixed_binding','signed_vsa','learned_global','learned_local'):
            return super().encode(s,q,variant,space)
        require(variant in VARIANTS and space in ('physical64','typed64'),'r5 variant')
        v,_,known,route=super().encode(s,q,'learned_local','typed64');v=v.astype(float);r=v.copy()
        if variant=='canonical_direct':r=self.canon(s);route={'role':'canonical','path':'canonical'}
        else:
            c=s.witness()[2];mode='orth'if variant=='aligned_orth'else'ridge'
            for kind,sl in [('role',slice(20,40)),('path',slice(48,64))]:
                k=f'{mode}/{kind}/{c}'
                if k in self.align:
                    t=unit(r[sl]@self.align[k]);r[sl]=t*np.linalg.norm(v[sl]);route[kind]=k
            r=unit(r)
            if variant=='alignment_sham':
                # Floating point float32 base anchor versus normalized aligned chart;
                # use exact FP64 unit baseline and enforce stable anchor.
                b=unit(v);r[:20]=b[:20];r[20:]=unit(r[20:])*np.linalg.norm(b[20:])
                r=semantic_sham(b,r,self.seed,('R5',*self.semantic_key(s)));route={k:'sham_'+x for k,x in route.items()}
        typed=r.astype(np.float32);out=transport(q,r)if space=='physical64'else typed.copy()
        return out,typed,known,route
