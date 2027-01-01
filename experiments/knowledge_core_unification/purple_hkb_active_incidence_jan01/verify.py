import json
from pathlib import Path

def verify():
 p=Path(__file__).parent;fs=sorted(p.glob('final_*.json'))+sorted(p.glob('dev_*.json'));fs=[f for f in fs if f.stat().st_size>0];sums={};receipts=local=0;direct=0;strict=0
 for f in fs:
  assert f.stat().st_size<400000
  d=json.loads(f.read_text());outs=[];outside=None
  for k,a in d['arms'].items():
   assert not a.get('initial',{}).get('adapter',{}).get('accepted',False)
   pl=a['plan'];assert not a.get('skipped')
   if pl['state']!='proposed_evidence_not_issued':assert 'acquisition_receipts'not in a;continue
   assert len(set(map(tuple,pl['picked'])))==d['budget'] and a['acquisition_receipts']==d['budget']*6
   assert len(a['measured_alpha'])==len(a['hypothetical_alpha'])==d['budget']
   assert a['model_heap_after']<=4096
   t=a['actual']['scope'];o=a['actual']['outside'];assert set(t)<={'near_exact','refused'} and sum(t.values())+sum(o.values())==192
   if outside is None:outside=o
   assert o==outside
   for c in a['controls'].values():assert c['actual']['outside']==o
   r=a['admission']
   if r['accepted']:
    assert r['global_bound']<=1e-6 and r['attempts'][f"{r['selected'][0]}:{r['selected'][1]}"]['fit_max']<=d['eps'] and t['refused']==0
    assert a['local_revoke']['exact_all'] and a['local_revoke']['old_stale'] and a['local_revoke']['actual']['scope']==t
    if d['rep']==300500:
     assert a['controls']['typed']['actual']['scope']['near_exact']==0
     if k=='incidence':assert a['controls']['unrestricted']['actual']['scope']['near_exact']==0;direct+=t['near_exact']
     else:assert a['controls']['unrestricted']['actual']['scope']['near_exact']==t['near_exact']
   else:assert t['near_exact']==0
   if d['eps']!=5e-8:
    assert d['eps']==1e-8 and not r['accepted'] and t['near_exact']==0
    strict+=a['acquisition_receipts'];continue
   sums.setdefault(k,[0,0]);sums[k][0]+=t['near_exact'];sums[k][1]+=t['refused'];receipts+=a['acquisition_receipts'];local+='local_revoke'in a
 assert sums=={'incidence':[22,156],'greedy':[65,113],'passive':[22,156],'directional':[0,41]}
 assert receipts==3264 and local==5 and direct==22 and strict==768
 print(f'{len(fs)} transparent records; main 3264 receipts, strong greedy65, incidence/passive22, directional0; exact lifecycle5; strict extra receipts{strict}')
if __name__=='__main__':verify()
