"""Conservative cue-only prototype resolver; explicit unknown refusal."""
import numpy as np
def unit(a):
    x=np.asarray(a,dtype=float);n=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>1e-12)

class Resolver:
    def __init__(self,train,mode='projected'):
        x=np.asarray(train,dtype=float)
        if x.ndim!=3 or x.shape[1]!=2 or x.shape[2]!=64 or len(x)<2 or not np.isfinite(x).all():raise ValueError('two trained sensory wordings / source')
        x=unit(x)
        if mode=='projected':
            _,s,Vh=np.linalg.svd(x.mean(axis=0),full_matrices=False);self.Q=Vh[s>1e-10].T.copy()
        elif mode=='raw':self.Q=np.empty((64,0))
        else:raise ValueError('mode')
        z=self.embed(x);self.proto=unit(z.mean(axis=1));self.tau=np.full(len(x),np.inf);self.margin=np.full(len(x),np.inf)
        cross=np.stack([z[:,0]@z[:,1].T,z[:,1]@z[:,0].T])
        for i in range(len(x)):
            others=[j for j in range(len(x)) if j!=i]
            genuine=cross[:,i,i];impostor=cross[:,others,i];rival=cross[:,i,others].max(axis=1)
            lo=float(genuine.min());hi=float(impostor.max());gap=float((genuine-rival).min())
            if lo>hi+1e-10 and gap>1e-10:
                self.tau[i]=(lo+hi)/2;self.margin[i]=gap/2
    def embed(self,x):
        a=unit(x);return unit(a-(a@self.Q)@self.Q.T)
    def predict(self,x,*,exclude=None,threshold=True):
        z=self.embed(x);scores=self.proto@z
        if not np.isfinite(scores).all() or np.linalg.norm(z)<=1e-12:return None
        if exclude is not None:scores[exclude]=-np.inf
        order=np.argsort(scores);i=int(order[-1]);margin=float(scores[i]-scores[order[-2]])
        if threshold and (scores[i]<self.tau[i] or margin<self.margin[i]):return None
        return i
