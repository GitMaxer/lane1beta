"""Exact bounded signed role bundle delta for observed quantized scalar transitions."""
import hashlib
import numpy as np
from balanced_scalar_hdc import ScalarPairCode
from stateless_scalar_hdc import StatelessScalarCode,config_pin

class ScalarBundle:
    def __init__(self,roles,d,q,seed,levels,stateless=False):
        if type(roles)is not tuple or not roles or len(roles)>128 or len(set(roles))!=len(roles):raise ValueError('bounded ordered scalar role roster')
        self.roles=roles;self.d=d;self.q=q;self.seed=seed;self.stateless=stateless
        cls=StatelessScalarCode if stateless else ScalarPairCode
        self.codes=[cls(d,q,seed+1009*i)for i in range(len(roles))]
        self.masks=np.random.default_rng(seed+1).choice(np.array([-1,1],np.int8),(len(roles),d))
        self.config=self._config();self.levels=self._levels(levels);self.version=0;self.trace=self.recompute(self.levels);self.pin=self._pin()
    def _config(self):
        return hashlib.sha256(repr((self.roles,self.d,self.q,self.seed,self.stateless)).encode()+self.masks.tobytes()+''.join(config_pin(c)for c in self.codes).encode()).hexdigest()
    def _levels(self,x):
        if type(x)is not tuple or len(x)!=len(self.roles) or any(type(v)is not int or not 0<=v<=self.q for v in x):raise ValueError('exact observed quantized scalar role extent')
        return x
    def _pin(self):
        return hashlib.sha256(b'lane.hdc.scalar-bundle.v1\0'+self.config.encode()+repr((self.version,self.levels)).encode()+self.trace.tobytes()).hexdigest()
    def recompute(self,levels):
        x=self._levels(levels)
        return sum((c.encode(l).astype(np.int16)*r for c,l,r in zip(self.codes,x,self.masks)),start=np.zeros(self.d,np.int16))
    def advance(self,revision,levels,old_pin):
        new=self._levels(levels)
        if type(revision)is not int or revision!=self.version+1 or old_pin!=self.pin or self._config()!=self.config or self._pin()!=self.pin:
            raise ValueError('exact contiguous current scalar bundle scope')
        t=self.trace.copy();changed=0;coords=0
        for j,(a,b,c) in enumerate(zip(self.levels,new,self.codes)):
            if a==b:continue
            changed+=1;p,q=c.count(a),c.count(b)
            if p==q:continue
            pos=c.positions(p,q)if self.stateless else c.order[min(p,q):max(p,q)].ravel()
            sg=np.tile(np.array([1,-1] if q>p else[-1,1],np.int16),abs(q-p))
            t[pos]-=2*sg*self.masks[j,pos];coords+=len(pos)
        if np.max(abs(t.astype(np.int32)))>len(self.roles):raise ValueError('bounded exact integer superposition')
        self.trace=t;self.levels=new;self.version=revision;self.pin=self._pin()
        return changed,coords
    @property
    def persistent_bytes(self):
        return self.trace.nbytes+self.masks.nbytes+sum(c.persistent_bytes if self.stateless else c.logical_bytes for c in self.codes)
