"""Post-hoc native stock acquisition diagnostics, no new physical ticks."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
KEYS=('input','features_sha','logit_sha','fresh')
STATE=('ec','dg','ca3','context','prediction_sha')
def compare(p):
 d=json.loads(p.read_text())['result'];rows=d['base']['free'];assert len(rows)==6
 out=[]
 for i in range(3):
  a,b=rows[i],rows[i+3];assert a['history']==b['history'] and a['targets']!=b['targets']
  matched=[]
  for x,y in zip(a['rows'],b['rows']):
   if x['pos']!=y['pos'] or x['prefix']!=y['prefix']:continue
   u,v=x['features'],y['features'];den=math.sqrt(sum(t*t for t in u)*sum(t*t for t in v));cos=sum(s*t for s,t in zip(u,v))/den if den else None
   matched.append(dict(pos=x['pos'],prefix=x['prefix'],eventful_both=bool(x['fresh'] and y['fresh']),argmax_a=x['argmax'],argmax_b=y['argmax'],target_a=x['target'],target_b=y['target'],rank_a=x['rank'],rank_b=y['rank'],features_cos=cos,features_L2=math.sqrt(sum((s-t)**2 for s,t in zip(u,v))),equal={k:x[k]==y[k] for k in KEYS}|{k:x['state'][k]==y['state'][k] for k in STATE}))
  out.append(dict(history=a['history'],expected_a=a['targets'],expected_b=b['targets'],actual_a=a['decisions'],actual_b=b['decisions'],finish_a=a['finish'],finish_b=b['finish'],same_complete_decisions=a['decisions']==b['decisions'],matched=matched))
 return dict(seed=d['seed'],arm=d['mode'],raw_receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pairs=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=[compare(p) for p in sorted(a.raw.glob('fresh_*_stock.json'))]
 (a.out/'stock_alias_audit.json').write_text(json.dumps(dict(method='post-hoc comparison of actually observed matching decision prefixes; not entire physical tick streams or causal proof',results=rows),ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for r in rows:
  matched=[q for p in r['pairs'] for q in p['matched']]
  print(r['seed'],'same decoded sequence',sum(p['same_complete_decisions'] for p in r['pairs']),'/3; matched positions',len(matched),'eventful',sum(x['eventful_both'] for x in matched),'equal keys',{k:sum(x['equal'][k] for x in matched) for k in KEYS+STATE})
