import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
M=statistics.median

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();raw=json.loads(a.raw.read_text());g=defaultdict(list)
 for r in raw:g[(r['seed'],r['n'],r['family'],r['prefix'],r['mode'])].append(r)
 rows=[]
 for (seed,n,f,prefix,mode),rs in sorted(g.items()):
  c=[x for x in rs if x['measurement']=='cpu'];m=[x for x in rs if x['measurement']=='python_alloc'];assert len(c)==2 and len(m)==1 and all(r['full_result_parity'] for r in rs);assert all(r['outcome']==rs[0]['outcome'] for r in rs)
  warm=[y for x in c for y in x['times'][1:]];cold=[x['times'][0] for x in c];reps=[M([y['cpu_ns'] for y in x['times'][1:]]) for x in c]
  rows.append(dict(seed=seed,n=n,family=f,prefix=prefix,mode=mode,**rs[0]['outcome'],cold_cpu_ns=M([x['cpu_ns'] for x in cold]),warm_cpu_ns=M([x['cpu_ns'] for x in warm]),cold_wall_ns=M([x['wall_ns'] for x in cold]),warm_wall_ns=M([x['wall_ns'] for x in warm]),python_peak_bytes=m[0]['python_peak_bytes'],python_retained_bytes=m[0]['python_retained_bytes'],baseline_rss_kib=M([x['baseline_peak_rss_kib'] for x in c]),cold_peak_rss_kib=M([x['peak_rss_kib'] for x in cold]),final_peak_rss_kib=M([x['times'][-1]['peak_rss_kib'] for x in c]),warm_rep_ratio=max(reps)/min(reps)))
 cases=defaultdict(dict);signatures={}
 for r in rows:
  k=(r['seed'],r['n'],r['family'],r['prefix']);cases[k][r['mode']]=r;s=(r['cert'],r['count'],r['work'],r['digest']);assert signatures.setdefault(k,s)==s
 pairs={};screen={}
 for mode in ('64k64','16k32'):
  for ref in ('legacy','lazy_fields','record_chunks'):
   for subset,fn in [('all',lambda k:True),('normal',lambda k:k[3]==1),('long',lambda k:k[3]>1),('extreme',lambda k:k[3]==65536)]:
    p=[(x[mode],x[ref]) for k,x in cases.items() if fn(k)];pairs[f'{mode}:{ref}:{subset}']=dict(n=len(p),cpu_new_over_ref=sum(x['warm_cpu_ns'] for x,y in p)/sum(y['warm_cpu_ns'] for x,y in p),median_cpu_ratio=M([x['warm_cpu_ns']/y['warm_cpu_ns'] for x,y in p]),peak_new_over_ref=sum(x['python_peak_bytes'] for x,y in p)/sum(y['python_peak_bytes'] for x,y in p),median_peak_ratio=M([x['python_peak_bytes']/y['python_peak_bytes'] for x,y in p]),strict_pareto_count=sum(x['warm_cpu_ns']<=y['warm_cpu_ns'] and x['python_peak_bytes']<=y['python_peak_bytes'] for x,y in p),max_peak_ratio=max(x['python_peak_bytes']/y['python_peak_bytes'] for x,y in p))
  allp=pairs[f'{mode}:lazy_fields:all'];long=pairs[f'{mode}:lazy_fields:long'];normal=pairs[f'{mode}:lazy_fields:normal'];extreme=pairs[f'{mode}:lazy_fields:extreme']
  screen[mode]=dict(memory_pass=allp['max_peak_ratio']<=1.10,cpu_long_pass=long['cpu_new_over_ref']<=1.05,cpu_normal_pass=normal['cpu_new_over_ref']<=1.05,meaningful_pass=extreme['peak_new_over_ref']<=.80 or long['cpu_new_over_ref']<=.90 or normal['cpu_new_over_ref']<=.90)
  screen[mode]['screen_pass']=all(screen[mode].values())
 a.output.write_text(json.dumps(dict(cases=rows,pairs=pairs,screen=screen),separators=(',',':')))
if __name__=='__main__':main()
