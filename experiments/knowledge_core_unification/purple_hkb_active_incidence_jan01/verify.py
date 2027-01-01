

def _purple_checked(condition, message=None):
    if not condition:
        if message is None: raise AssertionError()
        raise AssertionError(message())

import json
from pathlib import Path

def verify():
 p=Path(__file__).parent;fs=sorted(p.glob('final_*.json'))+sorted(p.glob('dev_*.json'));fs=[f for f in fs if f.stat().st_size>0];sums={};receipts=local=0;direct=0;strict=0
 for f in fs:
  _purple_checked((f.stat().st_size < 400000))
  d=json.loads(f.read_text());outs=[];outside=None
  for k,a in d['arms'].items():
   _purple_checked((not a.get('initial', {}).get('adapter', {}).get('accepted', False)))
   pl=a['plan'];_purple_checked((not a.get('skipped')))
   if pl['state']!='proposed_evidence_not_issued':_purple_checked(('acquisition_receipts' not in a));continue
   _purple_checked((len(set(map(tuple, pl['picked']))) == d['budget'] and a['acquisition_receipts'] == d['budget'] * 6))
   _purple_checked((len(a['measured_alpha']) == len(a['hypothetical_alpha']) == d['budget']))
   _purple_checked((a['model_heap_after'] <= 4096))
   t=a['actual']['scope'];o=a['actual']['outside'];_purple_checked((set(t) <= {'near_exact', 'refused'} and sum(t.values()) + sum(o.values()) == 192))
   if outside is None:outside=o
   _purple_checked((o == outside))
   for c in a['controls'].values():_purple_checked((c['actual']['outside'] == o))
   r=a['admission']
   if r['accepted']:
    _purple_checked((r['global_bound'] <= 1e-06 and r['attempts'][f"{r['selected'][0]}:{r['selected'][1]}"]['fit_max'] <= d['eps'] and (t['refused'] == 0)))
    _purple_checked((a['local_revoke']['exact_all'] and a['local_revoke']['old_stale'] and (a['local_revoke']['actual']['scope'] == t)))
    if d['rep']==300500:
     _purple_checked((a['controls']['typed']['actual']['scope']['near_exact'] == 0))
     if k=='incidence':_purple_checked((a['controls']['unrestricted']['actual']['scope']['near_exact'] == 0));direct+=t['near_exact']
     else:_purple_checked((a['controls']['unrestricted']['actual']['scope']['near_exact'] == t['near_exact']))
   else:_purple_checked((t['near_exact'] == 0))
   if d['eps']!=5e-8:
    _purple_checked((d['eps'] == 1e-08 and (not r['accepted']) and (t['near_exact'] == 0)))
    strict+=a['acquisition_receipts'];continue
   sums.setdefault(k,[0,0]);sums[k][0]+=t['near_exact'];sums[k][1]+=t['refused'];receipts+=a['acquisition_receipts'];local+='local_revoke'in a
 _purple_checked((sums == {'incidence': [22, 156], 'greedy': [65, 113], 'passive': [22, 156], 'directional': [0, 41]}))
 _purple_checked((receipts == 3264 and local == 5 and (direct == 22) and (strict == 768)))
 print(f'{len(fs)} transparent records; main 3264 receipts, strong greedy65, incidence/passive22, directional0; exact lifecycle5; strict extra receipts{strict}')
if __name__=='__main__':verify()
