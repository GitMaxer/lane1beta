"""Public compact result of exposed acquisition-stage diagnostic, once executed."""
import argparse,collections,hashlib,json
from pathlib import Path
from independent_run import MODES

def summarize(p):
 d=json.loads(p.read_text());r=d['result'];b=r['base'];t=r['training'];g=t['encoder_directions'];a=t['encoder_applied'];n=t['native_credit'];es=50256
 assert len(g)==len(a)==len(n)==len(b['updates'])==b['sll']
 phase=collections.defaultdict(lambda:dict(scored=0,mesh_writes=0,path_norm=0.,W_writes=0))
 for x,y,z in zip(g,a,n):
  assert len({x['tick'],y['tick'],z['tick']})==1 and x['target']==z['target']
  if not x['admitted']:assert y['actual_delta_norm']==0 and y['before_sha']==y['after_sha']
  key='EOS' if x['target']==es else ('onset' if x['onset'] else 'continuation')
  p0=phase[key];p0['scored']+=1;p0['mesh_writes']+=int(y['actual_delta_norm']>0);p0['path_norm']+=y['actual_delta_norm'];p0['W_writes']+=int(z['W_actual_delta']>0)
 free=[]
 for q in b['free']:
  first_wrong=next((i for i,(wanted,actual) in enumerate(zip(q['targets'],q['decisions'])) if wanted!=actual),None)
  wrong='complete' if q['complete'] else ('early_EOS' if first_wrong is not None and q['decisions'][first_wrong]==es else 'late_or_missing_EOS' if first_wrong is not None and q['targets'][first_wrong]==es else 'wrong_non_EOS' if first_wrong is not None else 'eventless' if q['finish']=='no_mesh_event' else 'other_incomplete')
  free.append(dict(source=q['source'],history=q['history'],expected=q['targets'],decisions=q['decisions'],complete=q['complete'],finish=q['finish'],classification=wrong,positions=[dict(pos=x['pos'],prefix=x['prefix'],fresh=x['fresh'],argmax=x['argmax'],rank=x['rank'],input_sha=x['input'],logit_sha=x['logit_sha'],features_sha=x['features_sha']) for x in q['rows']]))
 return dict(seed=r['seed'],arm=r['mode'],qualified=r['qualified'],source_pin=d['source'],source_digest=d['runtime_source_sha256'],torch_version=d['torch_version'],raw_receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),initial_state=r['initial'],post_state=r['post'],actual_matrix_delta=r['actual_matrix_delta'],physical_ticks=r['physical_ticks'],SLL=r['SLL'],phase_credit=phase,budget=t['budget'],free=free)

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);v=p.parse_args()
 results=[summarize(p) for p in sorted(v.raw.glob('acquisition_*.json'))];fails=[]
 for p in sorted(v.raw.glob('failed_*_*.txt')):
  _,seed,mode=p.stem.split('_',2)
  if not any(r['seed']==int(seed) and r['arm']==mode for r in results):fails.append(dict(seed=int(seed),arm=mode,error=p.read_text().splitlines()[-1],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 for seed in (301,302):
  a=[r for r in results if r['seed']==seed]
  assert not a or all(r['initial_state']==a[0]['initial_state'] for r in a)
 doc=dict(experiment='exposed acquisition-stage diagnostic; not independent holdout',completed=len(results),planned=12,failures=fails,pending=[dict(seed=s,arm=m) for s in (301,302) for m in MODES if not any(x['seed']==s and x['arm']==m for x in results+fails)],physical_ticks=sum(x['physical_ticks'] for x in results),SLL=sum(x['SLL'] for x in results),runs=results)
 (v.out/'acquisition_summary.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print(json.dumps({k:v for k,v in doc.items() if k!='runs'},indent=2))
if __name__=='__main__':main()
