import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
M=statistics.median

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();raw=json.loads(a.raw.read_text());group=defaultdict(list);phases=[]
 for r in raw:
  if r['measurement']=='phase':phases.append(r);continue
  group[(r['n'],r['family'],r['prefix'],r['mode'])].append(r)
 rows=[]
 for (n,f,prefix,mode),g in sorted(group.items()):
  cp=[x for x in g if x['measurement']=='cpu'];mem=[x for x in g if x['measurement']=='python_alloc'];assert len(cp)==2 and len(mem)==1 and all(x['full_result_parity'] for x in g)
  assert all(x['outcome']==g[0]['outcome'] for x in g)
  cold=[x['times'][0] for x in cp];warm=[y for x in cp for y in x['times'][1:]];per=[M([y['cpu_ns'] for y in x['times'][1:]]) for x in cp]
  rows.append(dict(n=n,family=f,prefix=prefix,mode=mode,**g[0]['outcome'],expected_digest=g[0]['expected_digest'],cold_cpu_ns=M([x['cpu_ns'] for x in cold]),warm_cpu_ns=M([x['cpu_ns'] for x in warm]),cold_wall_ns=M([x['wall_ns'] for x in cold]),warm_wall_ns=M([x['wall_ns'] for x in warm]),warm_cpu_rep_ratio=max(per)/min(per),python_peak_bytes=mem[0]['python_peak_bytes'],python_retained_bytes=mem[0]['python_retained_bytes'],baseline_rss_kib=M([x['baseline_peak_rss_kib'] for x in cp]),cold_peak_rss_kib=M([x['peak_rss_kib'] for x in cold]),final_peak_rss_kib=M([x['times'][-1]['peak_rss_kib'] for x in cp])))
 # Check all modes agree on exact certified output/count/work/digest (except
 # sham's intentionally invalid digest), and phase serialization agrees.
 signatures={}
 for r in rows:
  k=(r['n'],r['family'],r['prefix']);s=(r['cert'],r['count'],r['work'],r['expected_digest']);assert signatures.setdefault(k,s)==s
  assert r['mode']=='sham_no_digest' or r['digest']==r['expected_digest']
 for r in phases:
  k=(r['n'],r['family'],r['prefix']);o=r['outcome'];assert signatures[k]==(o['cert'],o['count'],o['work'],o['digest'])
 a.output.write_text(json.dumps(dict(cases=rows,phases=sorted(phases,key=lambda x:(x['n'],x['family'],x['prefix']))),separators=(',',':')))
if __name__=='__main__':main()
