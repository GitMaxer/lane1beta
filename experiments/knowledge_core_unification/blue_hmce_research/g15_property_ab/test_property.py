"""Small no-owner fixtures for causal transport and strict acquired gate."""
import base64,collections,copy,hashlib
import numpy as np
import torch
import panel_property as pp
import source_property as sp
from run_property import stats,dose_compat
from audit_property import transport_receipt,acquired
def tensor(t):
 a=t.detach().numpy().astype(np.float32);b=a.tobytes()
 return dict(b64=base64.b64encode(b).decode(),dtype='float32',sha256=hashlib.sha256(b).hexdigest(),shape=list(a.shape))
def req(v,m):
 if not v:raise RuntimeError(m)
def test():
 S,rows=pp.inventory();cases={r['key']:r for r in rows}
 q=torch.arange(1,65,dtype=torch.float32)/32
 for s in S:
  key=sp.source_key(s);opposite=sp.SYMBOLS if key[0].endswith('A')else sp.VALUES
  req(not any(o in s.prompt.lower()for o in opposite),'hidden counterpart absent')
  for mode in sp.MODES:
   delivered,receipt=sp.transport(q,key,mode);e=dict(receipt,source=s.source_id,mode=mode,input=tensor(q),delivered=tensor(delivered))
   r=transport_receipt(e,cases[s.source_id])
   req((r is None)==(mode=='stock'),'independent actual geometry audit')
   if mode!='stock':
    altered=copy.deepcopy(e);altered['delivered']=tensor(q)
    try:transport_receipt(altered,cases[s.source_id])
    except RuntimeError:pass
    else:raise AssertionError('zero-angle sham accepted')
 pre={};post={}
 for r in rows:
  k=r['key'];expected=[(pp.SYMBOL_IDS if r['dimension']=='A'else pp.VALUE_IDS)[(sp.SYMBOLS if r['dimension']=='A'else sp.VALUES).index(r['response'])],50256]
  pre[k]=dict(exact=False,expected=expected,ranks=[dict(eventful=True,winner=50256)],actual=dict(immediate_eos=True,learned_eos=True))
  post[k]=dict(exact=True,expected=expected,ranks=[dict(eventful=True,winner=expected[0])],actual=dict(immediate_eos=False,learned_eos=True))
 sm=stats(rows,pre,post);req(sm['strict_all32_acquired'] and sm['complete_bidirectional_acquired_links']==8 and sm['acquired_cross_role_sets']==8,'actual acquired-only all link groups')
 k=next(iter(pre));pre[k]['ranks'][0]['eventful']=False
 sm=stats(rows,pre,post);req(not sm['strict_all32_acquired']and sm['qualified_held_acquisition'][rows[0]['direction']] is None and not acquired(pre[k],post[k]),'silent pre no acquired eligibility, strict direction no-held-claim')
 d=dict(total=10.,ONSET=4.,STOP=6.,scored=80,ticks=480)
 req(dose_compat(d,d)['compatible']and not dose_compat(d,dict(d,ONSET=3.))['compatible']and not dose_compat(d,dict(d,scored=79))['compatible'],'matched total alone not sufficient phase dose or actual scored count')
 print('PASS 128 source/mode independent transport checks, reject altered angle, actual acquired-only direction/reciprocal/cross-role gates, actual phase dose incompatibility; no owner')
if __name__=='__main__':test()
