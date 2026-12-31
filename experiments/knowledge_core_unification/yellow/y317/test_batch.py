import unittest,base64,struct
from hashlib import sha256
import numpy as np
from ..y311.archive import pack,unpack,graph,MAGIC
from ..y292.envelope import replay
from .batch import unpack_many
class Tests(unittest.TestCase):
    def test_exact_mixed_length_raw_and_envelope(self):
        def enc(a):
            b=a.tobytes();return dict(shape=list(a.shape),sha256=sha256(b).hexdigest(),base64=base64.b64encode(b).decode())
        rng=np.random.default_rng(42);target=rng.integers(0,128,(128,4));w=rng.random((128,4),dtype=np.float32)*.2;initial=np.zeros(128,dtype='<f4');rec=dict(targets=target.tolist(),weights=enc(w),initial=enc(initial),base_retention=.7)
        meta=[];blobs=[]
        for i,k in enumerate([7,9,7,9,7]):
            m=dict(owner='o',source=f's{i}',encoder='e',pins=['p'],graph=graph(rec)[-1]);h=rng.random(k);env=np.zeros((k,128),dtype='<f4');env[0,0]=1;env[-2,1]=.7
            a=replay(initial,env,target,w,.7,h);s=np.where(a==0,-1,np.where(env>a-1e-8,0,-2)).astype('i1')
            # Explicitly preserve exact source map; candidate pack chooses compatible envelope or fallback.
            blobs.append(pack(a,s,h,rec,m,raw_only=(i==1)));meta.append(m)
        out=unpack_many(blobs,rec,meta)
        for i,(x,y,z) in enumerate(out):
            a,b,c=unpack(blobs[i],rec,meta[i]);np.testing.assert_array_equal(x.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(y,b);np.testing.assert_array_equal(z.view('<u8'),c.view('<u8'))
        with self.assertRaises(ValueError):unpack_many(blobs[:-1]+[blobs[-1][:-1]],rec,meta)
        with self.assertRaises(ValueError):unpack_many(blobs,rec,[*meta[:-1],{**meta[-1],'source':'stale'}])
        with self.assertRaises(ValueError):unpack_many(blobs,{**rec,'base_retention':.6},meta)
        tampered=blobs[-1][:-64]+bytes([blobs[-1][-64]^1])+blobs[-1][-63:-32]
        tampered+=sha256(tampered).digest()
        with self.assertRaises(ValueError):unpack_many([*blobs[:-1],tampered],rec,meta)
if __name__=='__main__':unittest.main()
