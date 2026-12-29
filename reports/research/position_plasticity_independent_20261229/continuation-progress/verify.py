"""Independent scalar provenance, budget, objective and paired outcome verifier."""
import argparse,json,hashlib,importlib.util
from pathlib import Path

def load(p):return json.loads(p.read_text())
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def audit(raw,prior,bank_verify):
 assert raw['progress_policy']=='worst_absolute_margin_same_position_actual_bank_plus_current_cap_previous_online';assert raw['snapshots'][0]==prior['snapshots'][0] and raw['anchor_keys']==prior['anchor_keys'] and raw['initial']==prior['initial'] and raw['rng']==prior['rng'];count=bank_verify.replay_bank(raw)
 caps={tuple(x['key']):x['actual_norm'] for x in prior['interventions']};continuations=[];max_over=0.;unmatched=[]
 for x in raw['interventions']:
  k=tuple(x['key']);cap=caps.get(k,0.);assert x['actual_norm']>=0
  if raw['mode']=='direction':
   assert x['baseline_norm_cap']==cap and x['prior_scored']==(k in caps) and x['actual_norm']<=cap+2e-5 and x['actual_norm']<=x['stock_norm']+2e-5 and x['violations']==0
   max_over=max(max_over,x['actual_norm']-cap)
   if k not in caps:unmatched.append(list(k))
   is_cont=k[2]>0 and x['target']!=50256
   assert (x['kind']=='continuation_progress')==is_cont
   if is_cont:
    ids=[j for j,z in enumerate(x['bank_keys']) if (z['i'],z['pos'],z['target'])==(k[1],k[2],x['target'])]+[len(x['bank_keys'])];assert ids==x['objective_indices']
    am=[x['after_margin'][j] for j in ids];assert am==x['actual_objective_margins'] and min(am)==x['actual_worst'] and abs(min(am)-x['predicted_worst'])<2e-5 and abs(x['predicted_worst']-x['near_worst']-x['objective_gain'])<1e-10 and x['objective_gain']>=-1e-7
    continuations.append(dict(key=list(k),target=x['target'],status=x['status'],old_worst=x['before_worst'],capped_nearest=x['near_worst'],predicted=x['predicted_worst'],actual=x['actual_worst'],gain=x['objective_gain'],cut_iterations=x['cut_iterations'],cap=x['baseline_norm_cap'],actual_norm=x['actual_norm'],objective_rows=len(ids),current_before=x['before_margin'][-1],current_after=x['after_margin'][-1]))
 last=raw['interventions'][-1];assert tuple(last['key'])==tuple(next(z for z in reversed(raw['events']) if z['used'])['key']);rows=list(zip(last['bank_keys'],last['after_margin']));qs=raw['snapshots'][-1]['queries'];failures=[]
 for q in qs:
  if q['teacher'] or q['complete']:continue
  bad=next((v for v in q['rows'] if v['correct_prefix'] and v.get('target') is not None and v['argmax']!=v['target']),None)
  if bad is None:failures.append(dict(case=q['i'],history=q['history_index'],decisions=q['decisions'],reason='no_incorrect_scored_prefix'));continue
  teacher=next(v for qq in qs if qq['teacher'] and qq['i']==q['i'] and qq['history_index']==q['history_index'] for v in qq['rows'] if v['pos']==bad['pos']);assert bad['logit_sha']==teacher['logit_sha'] and bad['target']==teacher['target']
  refs=[dict(wave=z['wave'],tick=z['tick'],read_sha=z['read_sha'],margin=m,read_matches_eval=z['read_sha']==bad['read_sha']) for z,m in rows if (z['i'],z['pos'],z['target'])==(q['i'],bad['pos'],bad['target'])]
  failures.append(dict(case=q['i'],history=q['history_index'],position=bad['pos'],target=bad['target'],rival=bad['rival'],margin=bad['margin'],eval_read_sha=bad['read_sha'],fresh=bad['fresh'],refs=refs,decisions=q['decisions']))
 return dict(bank_rows=count,max_budget_over=max_over,unmatched_prior=unmatched,continuations=continuations,first_failures=failures)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--stock',type=Path,required=True);a=p.parse_args();rows=[];ds=mod('direction_summary',a.fixed/'summary.py');bank=mod('live_bank_verify',a.online/'verify.py')
 for seed in (302,304):
  for b in (2,8):
   base=load(a.stock/f'{seed}_{b}_70.json');fixed=load(a.fixed/f'{seed}_{b}_direction.json');o=load(a.online/f'{seed}_{b}_direction.json');d=load(a.dir/f'{seed}_{b}_direction.json');s=load(a.dir/f'{seed}_{b}_sham.json');ad=audit(d,o,bank);ash=audit(s,o,bank);r=ds.compare(base,d,s);assert ds.same_pre(o,d) and ds.same_pre(fixed,d)
   r.update(online=ds.outcome(o),fixed=ds.outcome(fixed),candidate_audit=ad,sham_audit=ash,prior_online_free_retained=sum(a and b for a,b in zip(ds.outcome(o)['free'],r['direction']['free'])),prior_online_short_retained=sum(a and b for a,b in zip(ds.outcome(o)['free'][:3],r['direction']['free'][:3])))
   rows.append(r)
 arms={k:dict(free=sum(sum(r[k]['free_by_case']) for r in rows),short=sum(r[k]['free_by_case'][0] for r in rows),long=sum(r[k]['free_by_case'][1] for r in rows),teacher_correct=sum(r[k]['teacher_correct'] for r in rows),teacher_physical=sum(r[k]['teacher_physical'] for r in rows),mixed_positive=sum(v>0 for r in rows for v in r[k]['mixed_margins']),eos_correct=sum(r[k]['eos_correct'] for r in rows),eos_physical=sum(r[k]['eos_physical'] for r in rows),eventless=sum(r[k]['eventless'] for r in rows)) for k in ('stock','fixed','online','direction','sham')}
 result=dict(rows=rows,physical_ticks=sum(r['ticks'] for r in rows),SLL=sum(r['SLL'] for r in rows),arms=arms,continued_events=sum(len(r['candidate_audit']['continuations']) for r in rows),objective_gain_events=sum(x['gain']>1e-6 for r in rows for x in r['candidate_audit']['continuations']),max_budget_over=max(r['candidate_audit']['max_budget_over'] for r in rows),all_matched=sum(r['matched'] for r in rows),max_norm_diff=max(r['max_abs_norm_difference'] for r in rows),prior_online_free_retained=sum(r['prior_online_free_retained'] for r in rows),prior_online_short_retained=sum(r['prior_online_short_retained'] for r in rows))
 (a.dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print({k:v for k,v in result.items() if k!='rows'})
 for r in rows:
  print(r['seed'],r['boundary'],[r[k]['free_by_case'] for k in ('before','stock','fixed','online','direction','sham')],r['matched'],r['direction_status'],r['direction_anchor_violations'],r['sham_anchor_violations'],r['max_abs_norm_difference'],r['matched_path_norm'],'old',r['preserved_pre_free'],'online retained',r['prior_online_free_retained'],r['prior_online_short_retained'])
  for x in r['candidate_audit']['continuations']:print('  ',x['key'],x['target'],x['status'],[round(x[k],7) for k in ('old_worst','capped_nearest','predicted','actual','gain','current_before','current_after')], 'cuts',x['cut_iterations'])
  for x in r['candidate_audit']['first_failures']:print('  failure',x.get('case'),x.get('history'),x.get('position'),x.get('target'),x.get('margin'),[(z['wave'],round(z['margin'],6),z['read_matches_eval']) for z in x.get('refs',[])])
