import unittest,copy
import numpy as np
from ..y381.receipt import pack
from .verify import full_row,strict_local,strict_table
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
 def test_equal_count_wrong_mask_rejected(self):
    z=self.row()['rows'][0];g=np.full(128,-1.,dtype='<f4');g[0]=1.;e=np.ones(128,dtype='<i4');sp=(g>0).astype('<i4')
    volt=np.stack((g,np.zeros(128,dtype='<f4')));z['lanes']['voltage']=pack(volt)
    spikes=np.stack((sp,np.zeros(128,dtype='<i4'))).astype('<f4');z['lanes']['spikes']=pack(spikes)
    rec=dict(admitted=True,gap=pack(g),slope=pack(np.ones(128)),eligible=pack(e,'<i4'),baseline_spikes=pack(sp,'<i4'),base_count=1,predicted_count=1,actual_count=1,admitted_mask=True,target=1,max_margin_error=0.)
    z['local_receipts']={'0':rec};self.assertTrue(strict_local(z,0,'y395',1))
    spikes[0,0]=0;spikes[0,1]=1;z['lanes']['spikes']=pack(spikes)
    with self.assertRaisesRegex(ValueError,'spike masks differ'):strict_local(z,0,'y395',1)
    z['local_receipts']['0']={}
    with self.assertRaises(ValueError):strict_local(z,0,'y395',1)
 def test_fit_only_budget_reconstructed(self):
    from ..y395.profile import conservative
    seeds=['a','b','c','d'];table={}
    for i,s in enumerate(seeds):
      r=self.row()
      for z in r['rows']:
       a=np.zeros((2,128),dtype='<f4');a[:,:i+1]=1;z['lanes']['spikes']=pack(a)
      table['prototype',s,'A','keyed']=r
    budgets={s:conservative(np.stack([np.full((8,2),i+1,dtype=int) for i,k in enumerate(seeds) if k!=s])).tolist() for s in seeds}
    self.assertEqual(strict_table(table,'y395','cal_',seeds,{'budgets':budgets})['source_disjoint_schedules'],4)
    budgets['a'][0][0]+=1
    with self.assertRaisesRegex(ValueError,'source-disjoint'):strict_table(table,'y395','cal_',seeds,{'budgets':budgets})
if __name__=='__main__':unittest.main()
