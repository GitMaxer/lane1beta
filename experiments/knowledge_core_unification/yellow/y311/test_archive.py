import unittest,base64,struct
from hashlib import sha256
import numpy as np
from .archive import pack,unpack,graph,MAGIC
from ..y292.envelope import replay
class Tests(unittest.TestCase):
    def test_exact_and_fallback(self):
        def enc(a):
            b=a.tobytes();return dict(shape=list(a.shape),sha256=sha256(b).hexdigest(),base64=base64.b64encode(b).decode())
        target=np.arange(128).reshape(-1,1);w=np.full((128,1),.2,dtype='<f4');initial=np.zeros(128,dtype='<f4');rec=dict(targets=target.tolist(),weights=enc(w),initial=enc(initial),base_retention=.7)
        meta=dict(owner='o',source='s',encoder='e',pins=['p'],graph=graph(rec)[-1]);h=np.full(7,.5);env=np.zeros((7,128),dtype='<f4');env[0,0]=1;env[4,1]=1
        a=replay(initial,env,target,w,.7,h);s=np.where(a==0,-1,np.where(env>0,0,-2)).astype('i1')
        for raw in (False,True):
            b=pack(a,s,h,rec,meta,raw_only=raw);x,y,z=unpack(b,rec,meta);np.testing.assert_array_equal(x.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(y,s);np.testing.assert_array_equal(z,h)
            with self.assertRaises(ValueError):unpack(b,rec,{**meta,'source':'stale'})
            with self.assertRaises(ValueError):unpack(b[:-1],rec,meta)
        # Exact observation not reproducible from provided historical recurrence => store raw fallback.
        x=a.copy();x[1,0]*=.9;b=pack(x,s,h,rec,meta);self.assertLess(struct.unpack_from('<4I',b,len(MAGIC))[2],4);np.testing.assert_array_equal(unpack(b,rec,meta)[0],x)
