"""Current joint-shadow stock-only compute prior, never physical authority.
A missing own local spike in an actually evaluated joint action can defer a
singleton preview. This is empirical cross-action transfer, not hard proof.
Fixed every-third-tick fallback; selected action always independently previews.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack,event_pair

def defer(joint,index,*,mode='preview_stock'):
 if type(index) is not int or index<0:raise ValueError('current tick index')
 if mode!='preview_stock' or index%3==2 or joint is None or tuple(joint['subset'])!=(0,1) or joint['status']!='refused':return ()
 x=joint['raw'];r=x['receipt'];f=r['frame'];events=event_pair(f,r['decision']['tick'])
 if x['fatal']:return ()
 out=[]
 for z in range(2):
  d=r['deliveries'][z];l=x['local_rows'][z]
  if d is None or d['status']!='exact' or not np.any(unpack(d['realized'])>0) or not np.any(unpack(r['decision']['targets'][z])>0) or l is None or l.get('plan') is None or l.get('after') is None:continue
  p,a=l['plan'],l['after']
  if not (p['mode']=='stock' and p['reason']!='chemical_refusal' and p['extra_units']==0 and a['status']=='stock_verified' and a['dose_exact'] and a['safe_actual_dose'] and a['mask_exact'] and a['actual_count']==0 and not events[z] and not r['qualified'][z] and not np.any(unpack(f['spikes'])[z]>0) and x['measured_branch'][z] is not None):continue
  out.append(z)
 return tuple(out)
