"""Scalar nested-field verifier; certify the extension does not change original receipts."""
import argparse,json,copy
from pathlib import Path

def load(p):return json.loads(p.read_text())
def verify(r,base):
 c=copy.deepcopy(r);assert c.pop('nested_policy')=='actual_same_tick_zone_winner_mass_times_afferent';rows=[];mass_count=0;endpoint=0.
 for x in c['rows']:
  old={}
  for k in ('winner_mass_distance','zone_afferent_distance','train_zone_mass','eval_zone_mass','train_field_rebuilt','eval_field_rebuilt'):old[k]=x.pop(k)
  assert old['train_field_rebuilt'] and old['eval_field_rebuilt'];mass_count+=2
  if 'nested_offline_shapley' in x:
   sh=x.pop('nested_offline_shapley');assert len(sh['all_margins'])==32 and abs(sum(sh['contributions'].values())-sh['delta'])<1e-8
   endpoint=max(endpoint,abs(sh['all_margins'][0]-x['fixed_rival_train']),abs(sh['all_margins'][-1]-x['fixed_rival_eval']));assert endpoint<1e-5
   if x['eval_margin']<0:rows.append(dict(i=x['i'],history=x['history'],pos=x['pos'],target=x['target'],train_margin=x['train_margin'],eval_margin=x['eval_margin'],fixed_delta=x['fixed_rival_eval']-x['fixed_rival_train'],nested=sh,coarse=x['offline_shapley']['contributions'],**old))
 routes=[]
 for q in c['routes']:
  for x in q['rows']:
   n=x.pop('nested');routes.append(dict(case=q['case'],mode=q['mode'],pos=x['pos'],target=x['target'],margin=x['margin'],**n))
 assert c==base,'nested observations altered original trajectory receipts'
 return dict(seed=r['seed'],boundary=r['boundary'],physical_ticks=r['physical_ticks'],SLL=r['SLL'],field_rebuild_checks=mass_count,max_endpoint_error=endpoint,failures=rows,routes=routes)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args();rows=[]
 for b in (2,8):rows.append(verify(load(a.dir/f'mass_304_{b}.json'),load(a.dir/f'304_{b}.json')))
 result=dict(rows=rows,physical_ticks=sum(x['physical_ticks'] for x in rows),SLL=sum(x['SLL'] for x in rows),field_rebuild_checks=sum(x['field_rebuild_checks'] for x in rows),max_endpoint_error=max(x['max_endpoint_error'] for x in rows));(a.dir/'mass_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print({k:v for k,v in result.items() if k!='rows'})
 for x in rows:
  print('pair',x['seed'],x['boundary'])
  for y in x['failures']:
   print('failure',y['history'],y['pos'],y['target'],round(y['train_margin'],6),round(y['eval_margin'],6),'zone mass cos',round(y['winner_mass_distance']['cos'],5),'afferent cos',round(y['zone_afferent_distance']['cos'],5),'mass',y['train_zone_mass'],y['eval_zone_mass'],'nested', {k:round(v,5) for k,v in y['nested']['contributions'].items()})
   if y['history']==0:
    for r in x['routes']:
     if r['case']==y['i'] and r['pos']==y['pos']:print(' route',r['mode'],round(r['margin'],5),'field',r['field_to_train']['cos'],'mass',r['mass_to_train']['cos'],'aff',r['afferents_to_train']['cos'])
