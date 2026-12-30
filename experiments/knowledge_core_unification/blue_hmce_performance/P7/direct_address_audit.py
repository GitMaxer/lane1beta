"""Independent exact positive cleanup pole bytes→Flat index, direct G6 only."""
import argparse,collections,json
from pathlib import Path
import audit_badge as a

def audit(raw,limit):
 c=collections.defaultdict(collections.Counter);rows=[];prefix=None
 for r,info in a.prefix_read(raw,limit):
  if r is None:prefix=info;break
  if r['stage']!='panel'or not (r['tag']=='direct-pristine'or r['tag'].startswith('direct-block-')or r['tag']=='direct-after-relation-BPE-preflight'):continue
  cl=[]
  for x in r['events']:
   if x['stage']=='ca3_cleanup':a.arr(x['pole']);cl.append((x['pole']['sha256'],x['top_index']))
  s=a.one(r['events'],'selected_query');ev=[]
  for i,pole in enumerate(s['poles']):
   a.arr(pole);sh=pole['sha256'];ix=sorted({j for h,j in cl if h==sh and j>=0});native=s['indices'][i]if i<len(s['indices'])else None;status='unique_match'if len(ix)==1 and native in ix else 'unique_mismatch'if len(ix)==1 else 'ambiguous'if ix else'no_positive'
   c[r['tag']][status]+=1;ev.append(dict(sha=sh,matching_cleanup=ix,telemetry=native,status=status))
  rows.append(dict(tag=r['tag'],key=r['key'],owner_after=r['owner_after'],poles=ev))
 return dict(scope='exact actual positive cleanup bytes to reported Flat telemetry only; no causal claim',prefix=prefix,summary={k:dict(v)for k,v in c.items()},rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);a0=p.parse_args();d=audit(a0.raw,a0.prefix_bytes);a0.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(d['summary'])
