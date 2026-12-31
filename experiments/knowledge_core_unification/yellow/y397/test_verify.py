import unittest,copy
import numpy as np
from ..y381.receipt import pack
from .verify import full_row
class Test(unittest.TestCase):
 def row(self):
    out=[]
    for i in range(8):
        raw=np.zeros(128,dtype='<f4');src=np.full(128,-1,dtype='<i4')
        if i==2:raw[0]=1;src[0]=0
        z=np.zeros((2,128),dtype='<f4');lanes={k:pack(z) for k in ('voltage','threshold','refractory','spikes','basal','v_d','v_a')}
        lanes['tonic']=pack(np.full((2,128),1.5,dtype='<f4'))
        out.append(dict(tick=10+i+1,raw=pack(raw),sources=pack(src,'<i4'),current_events=int(i==2),active=[0,1],lanes=lanes,local_receipts={}))
    return dict(rows=out,first=2)
 def test_typed_clock_and_mass(self):
    r=self.row();self.assertEqual(full_row(r,10,False),(3072.,0))
    for k in ('clock','mass','source','receipt','first'):
        a=copy.deepcopy(r)
        if k=='clock':a['rows'][3]['tick']+=1
        elif k=='mass':a['rows'][3]['lanes']['tonic']=pack(np.zeros((2,128),dtype='f4'))
        elif k=='source':a['rows'][2]['current_events']=0
        elif k=='receipt':a['rows'][2]['local_receipts']={'0':{}}
        elif k=='first':a['first']=3
        with self.assertRaises(ValueError):full_row(a,10,False)
if __name__=='__main__':unittest.main()
