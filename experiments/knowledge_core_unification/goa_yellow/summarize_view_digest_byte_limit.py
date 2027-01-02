import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
M=statistics.median

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();raw=json.loads(a.raw.read_text());manifest=json.loads(a.manifest.read_text());expected={(x['seed'],x['n'],x['family'],x['prefix']):x for x in manifest};g=defaultdict(list)
 for r in raw:
  k=(r['seed'],r['n'],r['family'],r['prefix']);e=expected[k];assert r['canonical_bytes']==e['canonical_bytes'] and r['outcome']['work']==e['work'] and r['full_result_parity']
  cap=r['byte_cap'];assert cap==({'early':64,'one_under':e['canonical_bytes']-1,'exact':e['canonical_bytes']}[r['scenario']]);o=r['outcome']
  if cap>=e['canonical_bytes']:assert o['cert'] and o['count']==e['count'] and o['digest']==e['canonical_digest']
  else:assert not o['cert'] and o['count'] is o['digest'] is None and o['reason']=='serialized_view_byte_limit'
  g[(*k,r['scenario'],r['mode'])].append(r)
 rows=[]
 for (seed,n,f,prefix,scenario,mode),rs in sorted(g.items()):
  c=[x for x in rs if x['measurement']=='cpu'];m=[x for x in rs if x['measurement']=='python_alloc'];assert len(c)==2 and len(m)==1 and all(r['outcome']==rs[0]['outcome'] for r in rs)
  warm=[y for x in c for y in x['times'][1:]];cold=[x['times'][0] for x in c];reps=[M([y['cpu_ns'] for y in x['times'][1:]]) for x in c]
  rows.append(dict(seed=seed,n=n,family=f,prefix=prefix,scenario=scenario,mode=mode,byte_cap=rs[0]['byte_cap'],canonical_bytes=rs[0]['canonical_bytes'],**rs[0]['outcome'],cold_cpu_ns=M([x['cpu_ns'] for x in cold]),warm_cpu_ns=M([x['cpu_ns'] for x in warm]),cold_wall_ns=M([x['wall_ns'] for x in cold]),warm_wall_ns=M([x['wall_ns'] for x in warm]),python_peak_bytes=m[0]['python_peak_bytes'],python_retained_bytes=m[0]['python_retained_bytes'],baseline_rss_kib=M([x['baseline_peak_rss_kib'] for x in c]),cold_peak_rss_kib=M([x['peak_rss_kib'] for x in cold]),final_peak_rss_kib=M([x['times'][-1]['peak_rss_kib'] for x in c]),warm_rep_ratio=max(reps)/min(reps)))
 cases=defaultdict(dict)
 for r in rows:cases[(r['seed'],r['n'],r['family'],r['prefix'],r['scenario'])][r['mode']]=r
 pairs={}
 for scenario in ('early','one_under','exact'):
  for subset,fn in [('all',lambda k:True),('normal',lambda k:k[3]==1),('long',lambda k:k[3]>1),('extreme',lambda k:k[3]==65536)]:
   p=[(x['bounded'],x['legacy_post_check']) for k,x in cases.items() if k[4]==scenario and fn(k)]
   for x,y in p:assert (x['cert'],x['count'],x['digest'],x['work'],x['status'],x['reason'])==(y['cert'],y['count'],y['digest'],y['work'],y['status'],y['reason'])
   pairs[f'{scenario}:{subset}']=dict(n=len(p),bounded_cpu_over_legacy=sum(x['warm_cpu_ns'] for x,y in p)/sum(y['warm_cpu_ns'] for x,y in p),median_cpu_ratio=M([x['warm_cpu_ns']/y['warm_cpu_ns'] for x,y in p]),bounded_peak_over_legacy=sum(x['python_peak_bytes'] for x,y in p)/sum(y['python_peak_bytes'] for x,y in p),median_peak_ratio=M([x['python_peak_bytes']/y['python_peak_bytes'] for x,y in p]),bounded_faster_count=sum(x['warm_cpu_ns']<y['warm_cpu_ns'] for x,y in p),bounded_lower_peak_count=sum(x['python_peak_bytes']<y['python_peak_bytes'] for x,y in p))
 a.output.write_text(json.dumps(dict(cases=rows,pairs=pairs),separators=(',',':')))
 print(dict(raw_rows=len(raw),paired_cases=len(cases),all_manifest_parity=True))
if __name__=='__main__':main()
