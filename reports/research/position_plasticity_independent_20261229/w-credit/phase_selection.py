"""Fixed training-only phase selection and ordered phase accounting."""
import argparse,json,math,hashlib
from pathlib import Path
PHASES=('onset','continuation','eos')
REFS=('factor','off','literal_teacher')
def one(d,prior=None):
 rows=d['rows'];assert rows and d['mode'] in ('stock','guard','sham')
 for i,r in enumerate(rows):
  assert r['formula_residual']<1e-5 and r['optimizer']=='sgd' and r['weight_decay']==0
  assert r['phase']==('eos' if r['target']==50256 else 'onset' if r['pos']==0 else 'continuation') and r['native_update_norm']>=0
  for k in REFS:
   for j in (0,1):
    assert abs(r['after'][k][j]-r['before'][k][j]-r['delta'][k][j])<1e-9
    if i:assert abs(rows[i-1]['after'][k][j]-r['before'][k][j])<1e-9,('unattributed W gap',i,k,j)
    assert abs(r['delta'][k][j]-r['formula'][k][j])<1e-5
  if r['control']['accepted']:
   assert d['mode'] in ('guard','sham') and r['phase'] in d['selected'] and min(r['original_factor_delta'])< -1e-8
   assert abs(r['direction_norm']/r['original_norm']-1)<2e-6
   assert r['control']['cos']>=.5 and min(r['control']['current_dot_ratio'])>=.5
   if d['mode']=='guard':assert max(abs(x) for x in r['delta']['factor'])<1e-5
  else:assert r['actual_direction_sha']==r['original_direction_sha']
 res=dict(seed=d['seed'],mode=d['mode'],ordered_updates=len(rows),actual_norm_path=sum(r['native_update_norm'] for r in rows),max_formula_residual=max(r['formula_residual'] for r in rows),phases={},crossings={},endpoints={})
 for p in PHASES:
  rs=[r for r in rows if r['phase']==p]
  res['phases'][p]=dict(count=len(rs),native_norm_path=sum(r['native_update_norm'] for r in rs),admitted=sum(r['control']['accepted'] for r in rs),refs={k:[dict(harmful=sum(min(0,r['delta'][k][j]) for r in rs),helpful=sum(max(0,r['delta'][k][j]) for r in rs),net=sum(r['delta'][k][j] for r in rs)) for j in (0,1)] for k in REFS})
 for k in REFS:
  endpoint=[];cross=[]
  for j in (0,1):
   b=rows[0]['before'][k][j];a=rows[-1]['after'][k][j];delta=a-b
   assert abs(delta-sum(res['phases'][p]['refs'][k][j]['net'] for p in PHASES))<1e-8
   if prior is not None and k in ('factor','off'):
    x=next(q for q in prior['pairs'] if q['cue']==k and q['form']==0)['comparison'][j]
    assert abs(b-x['cross_delta'][0])<2e-5 and abs(delta-x['W_only'])<2e-5
   endpoint.append(dict(before=b,after=a,net=delta))
   cs=[]
   for i,r in enumerate(rows):
    x,y=r['before'][k][j],r['after'][k][j]
    if (x>0)!=(y>0):
     same=[z for z in rows[i+1:] if (z['wave'],z['i'])==(r['wave'],r['i'])]
     lesson_last=same[-1]['after'][k][j] if same else y
     later=next((k2 for k2 in range(i+1,len(rows)) if (rows[k2]['after'][k][j]>0)!=(y>0)),None)
     cs.append(dict(index=i,wave=r['wave'],lesson=r['i'],pos=r['pos'],phase=r['phase'],before=x,after=y,same_lesson_final=lesson_last,next_cross= later))
   cross.append(cs)
  res['endpoints'][k]=endpoint;res['crossings'][k]=cross
 return res
def select(rs):
 assert sorted(x['seed'] for x in rs)==[302,304] and all(x['mode']=='stock' for x in rs)
 return [p for p in PHASES if any(all(r['phases'][p]['refs']['factor'][j]['net']< -1e-4 for r in rs) for j in (0,1))]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--cross',type=Path,required=True);p.add_argument('--all',action='store_true');a=p.parse_args()
 prior={x['seed']:x for x in json.loads(a.cross.read_text())}
 modes=('stock','guard','sham') if a.all else ('stock',);rs=[]
 for seed in (302,304):
  for mode in modes:
   f=a.dir/f'{seed}_{mode}.json';d=json.loads(f.read_text());r=one(d,prior[seed] if mode=='stock' else None);r['receipt_sha256']=hashlib.sha256(f.read_bytes()).hexdigest();rs.append(r)
 stock=[r for r in rs if r['mode']=='stock'];sel=select(stock);artifact=dict(selected_phases=sel,selection_basis='stock exact training role factor contrast only; both seeds same rival net < -1e-4',runs=rs)
 out=a.dir/('all_summary.json' if a.all else 'selection.json');out.write_text(json.dumps(artifact,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print('selected',sel)
 for r in rs:
  print(r['seed'],r['mode'],'updates',r['ordered_updates'],'norm',r['actual_norm_path'],'residual',r['max_formula_residual'])
  for p,z in r['phases'].items():print(p,z['count'],z['admitted'],[(round(x['harmful'],4),round(x['helpful'],4),round(x['net'],4)) for x in z['refs']['factor']])
