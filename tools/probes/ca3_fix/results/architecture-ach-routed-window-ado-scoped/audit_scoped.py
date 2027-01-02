import json,sys,collections,statistics,gzip
from pathlib import Path
w=Path(__file__).parent;out={}
for s in (2239,):
 tag=f'{s}-color';n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['stage']!='summary' and 'exit -15'in (w/f'{tag}-guard.log').read_text()
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
 excluded=[z for z in n if z['stage']=='free'and z['window_mode']=='previous'];assert len(excluded)==2
 rr=[z for z in n if z['stage']=='free'and z['window_mode']!='previous'];assert len(rr)==128 and sum(z['stage']=='state_restore'and z['exact']for z in n)==8
 panels={m:{z['case']:z for z in rr if z['window_mode']==m}for m in ('stock','routed_single','routed_share','uniform')};assert all(len(p)==32 and set(p)==set(panels['stock'])for p in panels.values())
 base=panels['stock'];result={}
 def peak(z):
  a=collections.defaultdict(int)
  for t in z['neural']:a[t['clock']]+=t['spikes']
  return max(a.values(),default=0)
 for m,p in panels.items():
  g=collections.defaultdict(list);acts=[]
  for key,z in p.items():
   r=z['row'];g[r['pair']].append(z);assert r['full_rank'][0]['full_vocabulary_count']==50257 and len(z['actions'])<=1
   assert bool(z['actions'])==bool(base[key]['actions'])
   if z['actions']:
    a=z['actions'][0];b=base[key]['actions'][0];assert a['clock']==b['clock'] and a['actual_active']==b['actual_active'] and a['gate_weights']==b['gate_weights'] and a['previous_best']==b['previous_best'] and a['ado_before']==b['ado_before'];assert abs(sum(a['dose'])-a['drop'])<1e-6
    support=[i for i,v in enumerate(a['dose'])if v>0];assert set(support)<=set(a['actual_active']) if m in ('routed_single','routed_share')else True
    obs=[t for t in z['neural']if t['clock']>=a['clock']];first=[t for t in obs if t['clock']==a['clock']];assert set(t['zone']for t in first)==set(a['actual_active']) and all(abs(t['ado']-a['ado_after'][t['zone']])<1e-9 for t in first)
    acts.append({'case':key,'previous_active':a['previous_best_active'],'dose':a['drop'],'active_dose':sum(a['dose'][i]for i in a['actual_active']),'first_event':r['full_rank'][0]['eventful'],'exact':r['exact_eos'],'pyr_peak':peak(z),'zones_observed':sorted({t['zone']for t in obs}),'actual_first_active_dose_delivery':True,'action':a})
  result[m]={'available':sum(z['row']['full_rank'][0]['eventful']for z in p.values()),'exact':sum(z['row']['exact_eos']for z in p.values()),'both':sum(all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(v[0]['row']['split']=='heldout'and all(z['row']['exact_eos']for z in v)for v in g.values()),'actions':acts,'stock_exact_to_wrong':sum(base[k]['row']['exact_eos']and not z['row']['exact_eos']for k,z in p.items()),'stock_eventful_to_missing':sum(base[k]['row']['full_rank'][0]['eventful']and not z['row']['full_rank'][0]['eventful']for k,z in p.items()),'untouched_exact':sum(z['row']==base[k]['row']for k,z in p.items()if not z['actions']),'untouched_count':sum(not z['actions']for z in p.values())}
 for key,z in base.items():
  if z['actions']:
   drops=[panels[m][key]['actions'][0]['drop']for m in ('routed_single','routed_share','uniform')];assert max(drops)-min(drops)<1e-6
 h=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-ach-native-window-local-dose'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')));prior=[z for z in h if z['stage']=='free'and z['window_mode']=='stock'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');historical=sum(z['case']in base and all(z['row'][k]==base[z['case']]['row'][k] for k in fields)for z in prior)
 out[tag]={'historical_stock_raw_equal':historical,'historical_n':len(prior),'free':128,'excluded_partial_previous':len(excluded),'scope':'four complete restored panels only; interrupted overall','eval_ticks':sum(z['row']['physical_ticks']for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'panels':result,'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
