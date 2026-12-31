import unittest
from copy import deepcopy
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from .receipt import pack,unpack
from ..y350.relation import world,key,CONTEXT
from ..y370.store import Store
from ..y371.gateway import FactorComposition
from ..y379.route import StrictRoute
from .gateway import Gateway,receipt_pin
class Tests(unittest.TestCase):
    def test_typed_codec(self):
        a=np.arange(128,dtype='<i4');r=pack(a,'<i4');np.testing.assert_array_equal(unpack(r),a)
        for bad in (dict(r,dtype='<f8'),dict(r,shape=[129]),dict(r,sha256='0'*64),dict(r,base64='!'+r['base64'][1:])):
            with self.assertRaises(ValueError):unpack(bad)
    def test_receipt_must_match_named_route(self):
        body,_,_,names,_,_=world(24715);mem=HKB.acquire(body,('sense',),width=256,seed=24715)
        source={};context={c:[] for c in CONTEXT};names=names[:2]
        for j,s in enumerate(names):
            for i,c in enumerate(CONTEXT):
                forms=[[1,20,30+j,90,100+i,3],[2,20,30+j,90,100+i,4]]
                context[c]+=forms
                if c=='A':source[s]=forms
        r=StrictRoute(mem,source,context);base=Store(mem,'owner');chart=FactorComposition(mem,base);g=Gateway(r,chart,24715)
        k=key(names[0],'D');p,ps=qualified(mem,k);raw=np.zeros(128,dtype=np.float32);raw[0]=1;src=np.full(128,-1,dtype=np.int32);src[0]=0;basal=np.arange(256,dtype=np.float32).reshape(2,128)
        row=dict(ids=[2,20,30,90,103,3],proof=p,pins=ps,first=0,rows=[dict(tick=1,raw=pack(raw),sources=pack(src,'<i4'),current_events=1,lanes={'basal':pack(basal)})])
        pin=receipt_pin(row);got=g._prepare(row,expected_receipt_pin=pin);self.assertEqual(got[:2],(names[0],'D'));self.assertAlmostEqual(float(np.linalg.norm(got[2])),1.)
        wrong=dict(row,ids=[2,20,31,90,103,3])
        with self.assertRaises(ValueError):g._prepare(wrong,expected_receipt_pin=receipt_pin(wrong))
        bad=dict(row,first=None)
        with self.assertRaises(ValueError):g._prepare(bad,expected_receipt_pin=receipt_pin(bad))
        # All checksums are internally valid in the altered receipt, but the
        # independently held physical pin cannot authorize it.
        forged=deepcopy(row);forged['rows'][0]['lanes']['basal']=pack(basal[:,::-1])
        with self.assertRaisesRegex(ValueError,'receipt changed'):g._prepare(forged,expected_receipt_pin=pin)
        self.assertAlmostEqual(float(np.linalg.norm(g._prepare(forged,expected_receipt_pin=receipt_pin(forged))[2]-got[2])),2.)
        for field,value in (('tick',True),('current_events',True),('sources',pack(src,'<f4')),('raw',pack(raw,'<i4'))):
            altered=deepcopy(row);altered['rows'][0][field]=value
            with self.assertRaises(ValueError):g._prepare(altered,expected_receipt_pin=receipt_pin(altered))
        for index in (True,50257,-1):
            altered=dict(row,ids=[2,20,index,90,103,3])
            with self.assertRaises(ValueError):g._prepare(altered,expected_receipt_pin=receipt_pin(altered))
if __name__=='__main__':unittest.main()
