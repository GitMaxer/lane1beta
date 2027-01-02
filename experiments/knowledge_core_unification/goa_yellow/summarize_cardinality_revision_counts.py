import argparse,json,statistics
from collections import defaultdict
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();raw=json.loads(a.raw.read_text());by=defaultdict(dict)
 for r in raw:
  assert r['work']==sum(r[x] for x in ('extraction','request','verify','prep','solve','audit')) and r['work']<=r['n']*r['factor'];assert not r['cert'] or r['count']==r['truth']
  by[(r['seed'],r['n'],r['family'],r['factor'],r['step'])][r['mode']]=r
 modes=('full_large','full_legacy','count_rebuild','count_delta');summary={};pairs={}
 for factor in (100,300,10000):
  for subset,fn in [('all',lambda k:True),('common',lambda k:k[1]<=512),('large',lambda k:k[1]>512)]:
   for m in modes:
    rows=[v[m] for k,v in by.items() if k[3]==factor and fn(k) and m in v]
    if rows:summary[f'{factor}:{subset}:{m}']=dict(n=len(rows),cert=sum(r['cert'] for r in rows),work=sum(r['work'] for r in rows),cert_work=sum(r['work'] for r in rows if r['cert']),audit=sum(r['audit'] for r in rows),winner_reused=sum(r['winner_reused'] and r['cert'] for r in rows))
  for m in ('full_large','full_legacy','count_rebuild'):
   for subset,fn in [('all',lambda k:True),('unchanged',lambda k:k[4] in (1,2,3)),('small_changed',lambda k:k[4] in (4,5)),('empty',lambda k:k[4]==6),('restore_schema',lambda k:k[4]==7),('dirty',lambda k:k[4]==8),('base',lambda k:k[4]==0)]:
    p0=[(v['count_delta'],v[m]) for k,v in by.items() if k[3]==factor and fn(k) and m in v];p=[(x,y) for x,y in p0 if x['cert'] and y['cert']]
    if p0:pairs[f'{factor}:{m}:{subset}']=dict(n=len(p0),both_cert=len(p),delta_only=sum(x['cert'] and not y['cert'] for x,y in p0),ref_only=sum(y['cert'] and not x['cert'] for x,y in p0),both_cert_delta_work=sum(x['work'] for x,y in p),both_cert_ref_work=sum(y['work'] for x,y in p),delta_less=sum(x['work']<y['work'] for x,y in p),all_delta_work=sum(x['work'] for x,y in p0),all_ref_work=sum(y['work'] for x,y in p0))
 families={}
 for f in ('functional_pair','source_rich','sparse_unique'):
  for mode in modes:
   rows=[r for r in raw if r['factor']==10000 and r['family']==f and r['mode']==mode]
   if rows:families[f'{f}:{mode}']=dict(n=len(rows),cert=sum(r['cert'] for r in rows),work=sum(r['work'] for r in rows),audit=sum(r['audit'] for r in rows),prep=sum(r['prep'] for r in rows),solve=sum(r['solve'] for r in rows))
 a.output.write_text(json.dumps(dict(summary=summary,pairs=pairs,families=families),separators=(',',':')))
if __name__=='__main__':main()
