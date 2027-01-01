"""One exact immutable geometry owner; mutable scalar trace remains fully pinned."""
import numpy as np
from incremental_scalar_bundle import ScalarBundle
from balanced_scalar_hdc import ScalarPairCode
from stateless_scalar_hdc import StatelessScalarCode
from transactional_retention import exec_id

def freeze(x):
    y=np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape)
    if y.flags.writeable:raise AssertionError('immutable bytes-backed geometry')
    return y
def fields(c):
    if type(c)is ScalarPairCode:return (c.d,c.q,c.seed,c.n,c.antipodal)
    if type(c)is StatelessScalarCode:return (c.d,c.q,c.seed,c.n,c.half,c.domain,int(c.mask))
    raise ValueError('unsupported exact scalar code type')
class ImmutableScalarBundle(ScalarBundle):
    def __init__(self,*args,**kwargs):
        self._frozen=False;super().__init__(*args,**kwargs)
        self.masks=freeze(self.masks);self.codes=tuple(self.codes);self._roles=self.roles;self._code_refs=self.codes
        self._masks=self.masks;self._shape=(self.d,self.q,self.seed,self.stateless)
        refs=[]
        for c in self.codes:
            names=('order','initial')if type(c)is ScalarPairCode else('keys',)
            for k in names:setattr(c,k,freeze(getattr(c,k)))
            refs.append((c,fields(c),tuple((k,getattr(c,k))for k in names)))
        self._refs=tuple(refs);self._exec=exec_id()
        if super()._config()!=self.config:raise ValueError('immutable same geometry config')
        self._config_pin=self.config;self._frozen=True
    def _config(self):
        if not self._frozen:return super()._config()
        if (exec_id()!=self._exec or self.roles is not self._roles or self.codes is not self._code_refs
            or self.masks is not self._masks or self.masks.flags.writeable
            or (self.d,self.q,self.seed,self.stateless)!=self._shape or self.config!=self._config_pin):
            raise ValueError('foreign or changed immutable scalar geometry')
        for c,meta,arrays in self._refs:
            if fields(c)!=meta or any(getattr(c,k)is not v or v.flags.writeable for k,v in arrays):
                raise ValueError('foreign or changed immutable role code')
        return self._config_pin
