"""Independent scalar provenance, actual fixed-W margins and offline factor attribution checks."""
import argparse,json,hashlib,math
from pathlib import Path

def load(p):return json.loads(p.read_text())
def run_pair(r,prior):
 assert r['exact_prior_receipt'] and r['native_W_sha']==prior['snapshots'][-1]['state']['W'];events={tuple(z['key']):z for z in prior['events']};last=prior['interventions'][-1];anchors=dict(((z['target'],z['read_sha']),m) for z,m in zip(last['bank_keys'],last['after_margin']));last_key=tuple(last['key']);anchors[(events[last_key]['target'],events[last_key]['read_sha'])]=last['after_margin'][-1]
 ss=prior['snapshots'][-1]['queries'];teacher={(q['i'],q['history_index'],v['pos']):v for q in ss if q['teacher'] for v in q['rows']};free_failures={}
 for q in ss:
  if q['teacher'] or q['complete']:continue
  bad=next(v for v in q['rows'] if v['correct_prefix'] and v.get('target') is not None and v['argmax']!=v['target']);assert bad['logit_sha']==teacher[(q['i'],q['history_index'],bad['pos'])]['logit_sha'];free_failures[(q['i'],q['history_index'],bad['pos'])]=bad
 assert len(r['rows'])==len(teacher);seen=set();fail=[];recode=0;paired=0;max_recode=0.;max_reconstruct_gap=0.;train_margin_checks=0
 for row in r['rows']:
  k=(row['i'],row['history'],row['pos']);assert k not in seen;seen.add(k);v=teacher[k];t=events[(r['boundary']+1,row['i'],row['pos'])];assert row['target']==v['target']==t['target'] and row['eval_logit_sha']==v['logit_sha'] and row['eval_read_sha']==v['read_sha'] and row['train_read_sha']==t['read_sha'] and row['eval_margin']==v['margin'] and row['eval_fresh']==v['fresh'] and row['train_fresh']==t['fresh']
  max_recode=max(max_recode,row['train_recode_error'],row['eval_recode_error']);assert max_recode<2e-6;recode+=int(row['train_recode_exact'])+int(row['eval_recode_exact'])
  if (row['target'],row['train_read_sha']) in anchors and row['train_fresh']:
   assert abs(row['train_margin']-anchors[(row['target'],row['train_read_sha'])])<2e-5;train_margin_checks+=1
  if row['train_fresh'] and row['eval_fresh']:
   paired+=1;assert len(row['encoder_cross'])==4;assert abs(sum(row['block_delta'].values())-(row['fixed_rival_eval']-row['fixed_rival_train']))<1e-5
   for ix,m in ((0,row['train_margin']),(3,row['eval_margin'])):assert abs(row['encoder_cross'][ix]['margin']-m)<1e-5
   if 'offline_shapley' in row:
    sh=row['offline_shapley'];assert len(sh['all_margins'])==16 and abs(sum(sh['contributions'].values())-sh['delta'])<1e-8
    max_reconstruct_gap=max(max_reconstruct_gap,abs(sh['all_margins'][0]-row['fixed_rival_train']),abs(sh['all_margins'][-1]-row['fixed_rival_eval']));assert max_reconstruct_gap<1e-5
  if k in free_failures:fail.append(row)
 assert len(fail)==len(free_failures)
 routes={};route_rows={};route_rescues={}
 for q in r['routes']:
  assert q['rollback'] and q['mode'] in ('native_reset','no_release','no_son','training_readonly');arr=q['rows'];routes.setdefault(q['mode'],[]).extend(arr)
  for v in arr:
   base=teacher[(q['case'],0,v['pos'])];assert v['target']==base['target'] and v['reference_logit_sha']==base['logit_sha'];route_rows[(q['case'],q['mode'],v['pos'])]=v
   if q['mode']=='native_reset':assert v['logit_sha']==base['logit_sha'] and v['same_read']
 route_summary={m:dict(rows=len(v),exact=sum(x['logit_sha']==x['reference_logit_sha'] for x in v),same_read=sum(x['same_read'] for x in v),positive=sum(x['margin']>0 for x in v),eventful=sum(x['fresh'] for x in v),ticks=sum(x['ticks'] for x in r['routes'] if x['mode']==m)) for m,v in routes.items()}
 for row in fail:
  if row['history']==0:row['empty_history_route_controls']={m:route_rows[(row['i'],m,row['pos'])] for m in routes}
 assert sum(v['ticks'] for v in route_summary.values())==r['extra_route_ticks']
 return dict(seed=r['seed'],boundary=r['boundary'],physical_ticks=r['physical_ticks'],SLL=r['SLL'],native_replay_ticks=r['native_replay_ticks'],extra_route_ticks=r['extra_route_ticks'],rows=len(r['rows']),physical_pairs=paired,actual_recode_exact=recode,train_margin_checks=train_margin_checks,max_recode_error=max_recode,max_reconstruct_gap=max_reconstruct_gap,failures=fail,route_summary=route_summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--online',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in (302,304):
  for b in (2,8):
   x=load(a.dir/f'{seed}_{b}.json');prior=load(a.online/f'{seed}_{b}_direction.json');assert x['prior_sha256']==hashlib.sha256((a.online/f'{seed}_{b}_direction.json').read_bytes()).hexdigest();rows.append(run_pair(x,prior))
 result=dict(rows=rows,physical_ticks=sum(x['physical_ticks'] for x in rows),SLL=sum(x['SLL'] for x in rows),native_replay_ticks=sum(x['native_replay_ticks'] for x in rows),extra_route_ticks=sum(x['extra_route_ticks'] for x in rows),actual_read_pairs=sum(x['physical_pairs'] for x in rows),actual_recode_exact=sum(x['actual_recode_exact'] for x in rows),train_margin_checks=sum(x['train_margin_checks'] for x in rows),max_recode_error=max(x['max_recode_error'] for x in rows),max_reconstruct_gap=max(x['max_reconstruct_gap'] for x in rows),routes={m:{k:sum(x['route_summary'][m][k] for x in rows) for k in ('rows','exact','same_read','positive','eventful','ticks')} for m in rows[0]['route_summary']})
 (a.dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print({k:v for k,v in result.items() if k!='rows'})
 for r in rows:
  print('pair',r['seed'],r['boundary'],'rows',r['rows'],'recode',r['actual_recode_exact'],'physical',r['physical_pairs'],'margin checks',r['train_margin_checks'],'routes',r['route_summary'])
  for f in r['failures']:
   print(' failure',f['i'],f['history'],f['pos'],f['target'],f['eval_rival'],'train/eval',round(f['train_margin'],6),round(f['eval_margin'],6),'tick counts',f['train_ticks'],f['eval_ticks'],'winners',f['train_winners'],f['eval_winners'],'read cos',round(f['raw_distances']['read']['cos'],5),'input cos',round(f['source_distances']['transmitted']['cos'],5),'query cos',round(f['source_distances']['query']['cos'],5));print('  block delta', {k:round(v,5) for k,v in f['block_delta'].items()},'encoder-cross',[round(z['margin'],5) for z in f['encoder_cross']]); print('  shapley', {k:round(v,5) for k,v in f['offline_shapley']['contributions'].items()});print('  route',[(m,round(v['margin'],5),v['same_read']) for m,v in f.get('empty_history_route_controls',{}).items()])
