"""Audit diagnostic receipts, no execution of the organism, no qualification rule."""
import argparse, json, math
from pathlib import Path
KEYS=('W_only','read_only','interaction','total')
def close(a,b,tol=1e-5):
 assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<tol,(a,b)
def verify_row(row):
 if not all(row['fresh']):
  assert 'cross' not in row
  return False
 c=row['cross'];assert [(z['read_stage'],z['W_stage']) for z in c]==[(0,0),(0,1),(1,0),(1,1)]
 for z in c:
  s=z['scores'];assert len(s)==4 and len(z['blocks'])==5
  for i,t in enumerate(s):close(t,sum(b[i] for b in z['blocks']),1e-4)
  for j,m in enumerate(z['margins']):close(m,s[0]-s[j+1])
  assert 1<=z['garden_rank']<=50257 and 1<=z['quiet_rank']<=50257
 assert [c[k]['argmax'] for k in (0,3)]==row['argmax']
 for j,t in enumerate(row['terms']):
  m=[z['margins'][j] for z in c]
  for k,expected in zip(KEYS,(m[1]-m[0],m[2]-m[0],m[3]-m[2]-m[1]+m[0],m[3]-m[0])):close(t[k],expected)
  close(t['total'],sum(t[k] for k in KEYS[:-1]))
 return True
def paired(a,b):
 assert all(a['fresh']) and all(b['fresh'])
 if 'cue' in a:assert a['cue']==b['cue'] and b['i']==a['i']+3 and a['history']==b['history']
 else:assert a['history']==b['history']
 out=[]
 for j in range(2):
  d=[x['margins'][j]-y['margins'][j] for x,y in zip(a['cross'],b['cross'])]
  t={k:a['terms'][j][k]-b['terms'][j][k] for k in KEYS}
  close(t['total'],d[-1]-d[0]);close(t['total'],sum(t[k] for k in KEYS[:-1]))
  out.append(dict(cross_delta=d,**t))
 return out
def verify(d):
 assert d['seed'] in (302,304) and d['token_order_size']==50257 and d['track']==[11376,5897,3108,50256]
 assert d['archived_panel_queries']==52 and d['actual_literal_replays']==12 and d['actual_role_replays']==0 and d['rollback']
 role=d['physical_role_first'];lit=d['physical_literal_first'];assert len(role)==12 and len(lit)==6
 n=sum(verify_row(r) for r in role+lit)
 p=[]
 for mode in ('off','factor'):
  for i in range(3):
   a=next(x for x in role if x['i']==i and x['cue']==mode);b=next(x for x in role if x['i']==i+3 and x['cue']==mode)
   if all(a['fresh']) and all(b['fresh']):p.append(dict(cue=mode,form=i,comparison=paired(a,b)))
 for a in lit:
  if a['expected'][0]!=11376:continue
  b=next(x for x in lit if x['expected'][0]==5897 and x['history']==a['history'])
  if all(a['fresh']) and all(b['fresh']):p.append(dict(cue='literal',history=a['history'],comparison=paired(a,b)))
 return dict(seed=d['seed'],eligible=n,pairs=p)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 result=[verify(json.loads(path.read_text())) for path in a.paths]
 a.out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print('verified',sum(d['eligible'] for d in result),'actual pre/post eligible rows;',sum(len(d['pairs']) for d in result),'reciprocal pairs')
