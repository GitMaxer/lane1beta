"""Independent typed advisory archive pin, coverage, cost and recorded parity audit."""
import argparse,gzip,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
try:
    from .audit_zero_filter_voi_768 import filtered_choices
except ImportError:
    from audit_zero_filter_voi_768 import filtered_choices
if not __debug__:raise RuntimeError('audit requires assertions enabled')
PINS={
 'TYPED_VOI_ADVISORY_RESULTS.json':'dc4897d26580ecc84a0cc7f49d3fd69aec015c1d7afc64aa893904d58d748124',
 'TYPED_VOI_ADVISORY_PROTOCOL.md':'26b96c368ac813ec450b2a8d26854d23e03649fa781cff43ef19ce3df0cde0c4',
 'benchmark_typed_voi_advisory.py':'527f1aecd8dc217a5482546a411188657fd5c2378d363e1473c830ffa58a4cc2',
 'typed_voi_advisory.py':'53bc4757d837be6e3b87c16adfbdc6c4d4922dd11e99a242130d290f981e5193',
 'fixture_voi_action_menu.py':'5df0128c0a79f2170aa7da017ec9dfdd57620e676c959f269ae01e267d24c0a3',
 'U16_ZERO_FILTER_VOI_RESULTS.json.gz':'fd7de1e3dc3195795d95b12aae120479a306fe63fa504728700ece50b110a5f4',
 'U16_SHIFTED_BROAD_VOI_RESULTS.json.gz':'a454b91046dba1a1690defe5fac6146d23d14efa5a4fc50fe080840750403ebd',
 'U16_FROZEN_SWITCH_POLICY.json':'13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b',
}
FAMILIES=('reciprocal','decoy','guarded_shared','mixed')
CAPS=(0,64,256,512,1024,2048,2300,4096)
def audit(root):
 raw={n:(root/n).read_bytes() for n in PINS}
 assert all(sha256(raw[n]).hexdigest()==v for n,v in PINS.items())
 d=json.loads(raw['TYPED_VOI_ADVISORY_RESULTS.json'])
 assert d['source_sha256']==PINS['benchmark_typed_voi_advisory.py'] and d['protocol_sha256']==PINS['TYPED_VOI_ADVISORY_PROTOCOL.md']
 assert d['module_sha256']=={k:PINS[k] for k in ('typed_voi_advisory.py','fixture_voi_action_menu.py')}
 assert d['source_files']==62 and d['provider_reveals']==0 and d['production_admitted'] is False
 ar=json.loads(gzip.decompress(raw['U16_ZERO_FILTER_VOI_RESULTS.json.gz']))
 sh=json.loads(gzip.decompress(raw['U16_SHIFTED_BROAD_VOI_RESULTS.json.gz']))
 tab={tuple(k):v for k,v in json.loads(raw['U16_FROZEN_SWITCH_POLICY.json'])['learned_table']}
 selected=[]
 for fam in FAMILIES:
  selected.extend(('archived',r['seed'],fam,True,r) for r in [x for x in ar['rows'] if x['eligible'] and x['family']==fam][:16])
 present={r[1] for r in selected}
 for r in ar['rows']:
  if r['eligible'] and r['choices_before_outcome']['filter_static']!=r['choices_before_outcome']['guarantee'] and r['seed'] not in present:
   selected.append(('targeted_prior',r['seed'],r['family'],True,r));present.add(r['seed'])
 r=next(r for r in sh['rows'] if r['seed']==759031);selected.append(('targeted_prior',r['seed'],r['family'],True,r))
 for i in range(64):
  seed=791101+13*i;fam=random.Random(seed+259311).choice(FAMILIES);selected.append(('fresh',seed,fam,i>=32,None))
 assert len(selected)==len(d['rows'])==133
 count=Counter();tot=Counter();capstats={str(c):dict(attempts=0,qualified=0) for c in CAPS};seen=set();archived_parity=0;max_feature=0
 for (part,seed,fam,shift,old),r in zip(selected,d['rows']):
  assert (r['part'],r['seed'],r['family'],r['shift'])==(part,seed,fam,shift)
  assert r['eligible'] # this archived sample's all eligible; no future selection claim
  count[part]+=1;tot['issuer_work']+=r['producer_issue_work'];tot['caller_pin_work']+=r['external_pin_work']
  fs=tuple(a['features'] for a in old['actions']) if old is not None else None
  if fs is not None:
   base,chosen,sw=filtered_choices(fs,tab)
   assert [(r['modes'][mode]['baseline'],r['modes'][mode]['suggested'],r['modes'][mode]['switched']) for mode in ('filtered_static','filtered_frozen')]==[(base,base,False),(base,chosen,sw)]
   archived_parity+=2
  for mode in ('filtered_static','filtered_frozen'):
   x=r['modes'][mode];c=x['cost'];n=r['modes']['filtered_static']['cost']['selection']-1
   assert 0<=n<=3 and x['work']==sum(c.values())<=8192
   feature=sum(c[k] for k in ('cheap_features','rich_features','bound_features','selection'))
   max_feature=max(max_feature,feature);assert feature<=512
   assert c['policy_validation']==135 and c['selection']==(1+n if mode=='filtered_static' else 6+4*n)
   assert c['catalog']+c['logical']+c['question_menu']==x['reference_base_work']
   if x['suggested'] is None:assert x['baseline'] is None and not x['switched']
   else:assert 0<=x['baseline']<n and 0<=x['suggested']<n and x['switched']==(x['baseline']!=x['suggested'])
   tot['mode_calls']+=1;tot['adapter_work']+=x['work'];tot['demand_work']+=c['independent_demand']
  wants=part in ('archived','fresh') and (part,fam) not in seen
  assert ('cap_lattice' in r)==wants
  if wants:
   seen.add((part,fam))
   for k,x in r['cap_lattice'].items():
    assert int(k) in CAPS and x['work']<=int(k)
    capstats[k]['attempts']+=1;capstats[k]['qualified']+=int(x['qualified'])
    if x['qualified']:assert x['work']==r['modes']['filtered_frozen']['work'] and x['status']==r['modes']['filtered_frozen']['status']
    else:assert x['status'] in ('deferred','refused')
 assert capstats==d['capstats']
 assert count==Counter({'archived':64,'targeted_prior':5,'fresh':64})
 return dict(pins=PINS,counts=dict(count),totals=dict(tot),max_feature_work=max_feature,
             independent_archived_choice_parity=archived_parity,capstats=capstats,
             fresh_raw_features_not_exported=True,provider_reveals=0,production_admitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 a.output.write_text(json.dumps(audit(a.root),indent=2,sort_keys=True)+'\n')
