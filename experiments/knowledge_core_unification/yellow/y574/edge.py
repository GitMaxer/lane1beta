"""Pure receipt selection. No topology writes; no physical authority."""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,pair
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y569.run import norm
TICK_CAP=F(8); TOTAL_CAP=F(32)

def represented(raw):
 a=np.asarray(raw);assert a.dtype==np.float32 and np.isfinite(a).all();b=a*np.float32(1.5)
 if not np.isfinite(b).all():return None
 assert np.all((b==0)|(np.signbit(a)==np.signbit(b)))
 return b,norm(b.astype('f8')-a.astype('f8'))

def select(shadow,subset,remaining):
 assert F(0)<=remaining<=TOTAL_CAP
 eligible=[]
 for r in shadow['edges']:
  e=tuple(r['edge']);a=unpack(r['raw']);assert np.array_equal(a,unpack(r['delivered'])) and r['gain']==1.
  if e[1] not in subset or not all(safety(r['chemistry'])[z] for z in e) or not np.any(a):continue
  q=represented(a)
  if q is None:continue
  b,c=q
  if F(0)<c<=min(TICK_CAP,remaining):eligible.append((-norm(a),e,r,c))
 if not eligible:return None
 _,e,r,c=min(eligible,key=lambda v:v[:2])
 out=dict(edge=e,gain=1.5,expected=r,cost=pair(c),shadow_sha=digest(shadow),subset=tuple(subset),remaining=pair(remaining),physical_authority=False)
 return dict(out,sha=digest(out))

def action_sha(decision,action):return digest(dict(branch=decision['sha'],edge=action['sha'] if action else None))

def check_action(action,shadow,subset,remaining):
 if digest(action)!=digest(select(shadow,subset,remaining)):raise ValueError('stale or changed current edge action')
 return True

def current_raw(receipt,action):
 assert action['sha']==digest({k:v for k,v in action.items() if k!='sha'}) and action['physical_authority'] is False
 assert digest(receipt)==digest(action['expected']),'current selected raw connector/input/chemistry changed'
 a=unpack(receipt['raw']);b,c=represented(a)
 assert c==F(*action['cost']) and c<=min(TICK_CAP,F(*action['remaining']));return b

def paired(a,b,subset):
 """Strict same-root local intervention witnesses; no inference from gain alone."""
 assert a['receipt']['decision']==b['receipt']['decision'] and a['edge']['previous']==b['edge']['previous']
 ae,be=a['edge'],b['edge'];assert ae['weights']==be['weights'] and digest(ae['broadcast'])==digest(be['broadcast'])
 assert a['receipt']['frame']['active']==b['receipt']['frame']['active']
 for r,s in zip(ae['edges'],be['edges'],strict=True):
  assert all(digest(r[k])==digest(s[k]) for k in ('edge','tick','input','raw','chemistry','mode','weight_sha'))
  assert np.array_equal(unpack(s['delivered']),unpack(r['raw'])*np.float32(s['gain']))
 for x,y in zip(a['receipt']['deliveries'],b['receipt']['deliveries'],strict=True):
  if digest(x)!=digest(y):return dict(matched=False,reason='branch_delivery_changed')
 for z in subset:
  l=a['local_rows'][z];r=b['local_rows'][z]
  if l is None or r is None or digest(l['chemistry'])!=digest(r['chemistry']):return dict(matched=False,reason='local_chemistry_changed')
 return dict(matched=True,reason='same_current_branch_dose_and_local_chemistry')
