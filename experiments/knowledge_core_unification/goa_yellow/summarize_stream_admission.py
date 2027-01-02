"""Verify exact prior canonical digest/work parity and summarize opt-in runs."""
import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
M=statistics.median

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--prior-stream-summary',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 R=json.loads(a.raw.read_text());prior=json.loads(a.prior_stream_summary.read_text())['cases'];by={(x['n'],x['family'],x['prefix']):x for x in prior if x['mode']=='legacy_digest'};g=defaultdict(list)
 for r in R:
  k=(r['n'],r['family'],r['prefix']);x=by[k];assert r['outcome']=={z:x[z] for z in ('cert','count','work','digest')};assert r['full_result_parity'] and r['lazy_import_exact'];g[(*k,r['mode'])].append(r)
 summary=[]
 for (n,f,prefix,mode),rs in sorted(g.items()):
  c=[x for x in rs if x['measurement']=='cpu'];m=[x for x in rs if x['measurement']=='python_alloc'];assert len(c)==2 and len(m)==1;warm=[y for x in c for y in x['times'][1:]];cold=[x['times'][0] for x in c];reps=[M([y['cpu_ns'] for y in x['times'][1:]]) for x in c]
  summary.append(dict(n=n,family=f,prefix=prefix,mode=mode,**rs[0]['outcome'],cold_cpu_ns=M([x['cpu_ns'] for x in cold]),warm_cpu_ns=M([x['cpu_ns'] for x in warm]),cold_wall_ns=M([x['wall_ns'] for x in cold]),warm_wall_ns=M([x['wall_ns'] for x in warm]),python_peak_bytes=m[0]['python_peak_bytes'],python_retained_bytes=m[0]['python_retained_bytes'],baseline_rss_kib=M([x['baseline_peak_rss_kib'] for x in c]),cold_peak_rss_kib=M([x['peak_rss_kib'] for x in cold]),final_peak_rss_kib=M([x['times'][-1]['peak_rss_kib'] for x in c]),warm_rep_ratio=max(reps)/min(reps)))
 a.output.write_text(json.dumps(summary,separators=(',',':')))
 print(dict(raw_rows=len(R),case_arms=len(summary),all_prior_work_digest_equal=True))
if __name__=='__main__':main()
