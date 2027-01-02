"""Combine frozen additional narrow arm without fitting or held selection."""
import argparse,gzip,json
from pathlib import Path
try:
    from .benchmark_prefix_selection import controls,metrics,delta
except ImportError:
    from benchmark_prefix_selection import controls,metrics,delta
def read(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def summarize(p,n):
 st={int(k):v for k,v in p['static'].items()};out={}
 for part,rs in p['parts'].items():
  z=controls(rs,st);nr={r['seed']:r['trials'] for r in n['parts'][part]};s={}
  for fee in ('free','rule','learn'):
   a=z['shape_rule'][:];o=z['oracle_'+fee][:]
   for j,x in enumerate(a):
    if x[0] in nr:
     a[j]=(*x[:3],nr[x[0]][str(x[2])][fee])
     v=nr[x[0]][str(x[2])][fee]
     if (not v[0],v[1])<(not o[j][3][0],o[j][3][1]):o[j]=(*x[:3],v)
   s[fee]={'strong_shape':metrics(a),'aug_oracle':metrics(o),'oracle_delta_fixed':delta(z['fixed_cap'],o),'oracle_delta_shape':delta(a,o)}
  out[part]=s
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--primary',required=True);p.add_argument('--narrow',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 Path(a.output).write_text(json.dumps(summarize(read(a.primary),read(a.narrow)),indent=2,sort_keys=True)+'\n')
