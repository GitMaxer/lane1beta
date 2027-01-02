"""Actual clause-phase coverage gate; separate opposing roles and invariance."""
import json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
w=Path(sys.argv[1])
modes=sys.argv[2:] or ['stock']
def load(m):
 r=list(map(json.loads,(w/f'{m}-main.jsonl').open()))
 assert r[0]['runtime']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71' and r[0]['checkout']=='d8bce5d6c5147b59b21cd331584a1efc85435c44'
 c={x['key']:x for x in r[0]['cases']}
 F={(x['label'],x['case']):x for x in r if x['stage']=='free'}
 assert len(F)==40 and len(c)==20
 assert len([z for z in r if z['stage']=='restore' and z['exact']])==2
 tr=[x for x in r if x['stage']=='train'];assert len(tr)==3 and all(len(x['schedule'])==16 for x in tr)
 S={x['case']:x for x in r if x['stage']=='stop'}
 complete=r[-1]['stage']=='summary' and r[-1]['status']=='complete'
 if complete:assert len(S)==20 and all(x['exact_owner'] and len(x['rows'])==1 for x in S.values()) and 'exit 0' in (w/f'{m}-guard.log').read_text()
 def prep_audit(z):
  s=[x for x in z['preps'] if x['kind']=='selection'];p=[x for x in z['preps'] if x['kind']=='prepare']
  assert len(s)==len(p)==1 and s[0]['actual_return_poles']==p[0]['poles']
  s=s[0];p=p[0]
  assert not s['applied'] if m=='stock' else s['applied']==s['qualified']
  if s['qualified']:
   assert len(s['actual_native_poles'])==2 and [x['phase'] for x in s['chosen']]==[0,1] and [x['sha'] for x in s['chosen']]==s['actual_native_poles']
  if s['applied']:
   assert all(abs(q-1/1.25**.5)<1e-5 for q in s['angle_cos'])
   assert [x['selected_phase'] for x in s['source_map']]==[0,1]
   assert [x['source_phase'] for x in s['source_map']]==([0,1] if m=='phase' else [1,0])
  f=[x for x in z['physical'] if x['pos']==0];assert len(f)==1
  f=f[0];rr=z['row']
  if rr['full_rank'][0]['eventful']:
   assert f['feature']['sha']==rr['full_rank'][0]['feature_sha256'] and f['eventful']
  return {'pole_count':len(s['actual_native_poles']),'qualified':s['qualified'],'applied':s['applied'],'chosen_phases':[x['phase'] for x in s['chosen']],'raw_clauses':s['raw_clauses'],'indices':s['native_selected_ids'],'source_map':s['source_map'],'native_poles':s['actual_native_poles'],'returned_poles':s['actual_return_poles'],'actual_query':f['actual_query']['sha'],'actual_presented':f['actual_presented']['sha'],'actual_feature':f['feature']['sha'],'eventful':f['eventful'],'first_correct':rr['first_correct'],'exact':rr['exact_eos'],'first_winner':rr['decision_ids'][0] if rr['decision_ids'] else None,'immediate_eos':rr['immediate_eos']}
 records={k:prep_audit(z) for k,z in F.items()}
 rows={k:dict(records['after_training',k],target=x['target'],split=x['split'],kind=x['kind'],teacher_stop=(S[k]['rows'][0]['eventful'] and S[k]['rows'][0]['winner']==50256) if k in S else None) for k,x in c.items()}
 roles=defaultdict(list);order=defaultdict(list);phrase=defaultdict(list)
 for k,x in c.items():
  roles[x['pair']].append(k)
  if x['kind']=='joint':
   order[(x['view'],x['query'],x['assignment'])].append(k)
   phrase[(x['order'],x['query'],x['assignment'])].append(k)
 def pairs(groups,distinct):
  out=[]
  for group,ks in groups.items():
   assert len(ks)==2 and len({c[k]['target'] for k in ks})==(2 if distinct else 1)
   rr=[rows[k] for k in ks]
   selections=[next(v for v in F['after_training',k]['preps'] if v['kind']=='selection') for k in ks]
   clause_vectors=[{x['phase']:x['source']['vector'] for x in s['clauses']} for s in selections]
   common_phases=sorted(set(clause_vectors[0])&set(clause_vectors[1]))
   clause_l2={str(j):math.sqrt(sum((a-b)**2 for a,b in zip(clause_vectors[0][j],clause_vectors[1][j]))) for j in common_phases}
   out.append({'pair':str(group),'cases':ks,'heldout_both':all(c[k]['split']=='heldout' for k in ks),'both_qualified':all(z['qualified'] for z in rr),'both_applied':all(z['applied'] for z in rr),'both_exact':all(z['exact'] for z in rr),'both_eventful':all(z['eventful'] for z in rr),'same_native_poles':rr[0]['native_poles']==rr[1]['native_poles'],'same_native_poles_reversed':rr[0]['native_poles']==rr[1]['native_poles'][::-1],'actual_clause_l2_by_phase':clause_l2,'same_query':rr[0]['actual_query']==rr[1]['actual_query'],'same_presented':rr[0]['actual_presented']==rr[1]['actual_presented'],'same_feature':rr[0]['actual_feature']==rr[1]['actual_feature'],'winners':[z['first_winner'] for z in rr]})
  return out
 rp=pairs(roles,True); op=pairs(order,False);pp=pairs(phrase,False)
 def agg(ks):
  z=[rows[k] for k in ks];return {'n':len(z),'exact':sum(x['exact'] for x in z),'available':sum(x['eventful'] for x in z),'multi':sum(x['pole_count']>1 for x in z),'qualified':sum(x['qualified'] for x in z),'applied':sum(x['applied'] for x in z),'teacher_stop':sum(x['teacher_stop'] is True for x in z) if complete else None,'winners':dict(Counter(str(x['first_winner']) for x in z))}
 def pair_agg(pr):
  z=[x for x in pr if x['heldout_both']];return {'n':len(z),'both_qualified':sum(x['both_qualified'] for x in z),'both_applied':sum(x['both_applied'] for x in z),'both_exact':sum(x['both_exact'] for x in z),'qualified_both_exact':sum(x['both_qualified'] and x['both_exact'] for x in z)}
 res={'complete':complete,'initial_rows':{k:F['initial',k]['row'] for k in c},'checkout':r[0]['checkout'],'runtime':r[0]['runtime'],'owner':r[0]['owner'],'train_schedule':[x['schedule'] for x in tr],'train_ticks':sum(x['ticks'] for x in tr),'updates':sum(x['updates'] for x in tr),'eval_ticks':sum(x['row']['physical_ticks'] for x in F.values())+sum(x['physical_ticks'] for x in S.values()),'free':len(F),'teacher_stop_rows':len(S),'train_clause':agg([k for k,x in c.items() if x['kind']=='clause']),'train_joint':agg([k for k,x in c.items() if x['kind']=='joint' and x['split']=='train']),'heldout':agg([k for k,x in c.items() if x['split']=='heldout']),'heldout_roles':pair_agg(rp),'heldout_order':pair_agg(op),'heldout_phrase':pair_agg(pp),'role_pairs':rp,'order_pairs':op,'phrase_pairs':pp,'rows':rows}
 res['coverage_gate']=res['heldout_roles']['both_qualified']>=2 and res['heldout_order']['both_qualified']>=1
 return res
out={m:load(m) for m in modes}
if len(out)>1:
 assert all(out[m]['owner']==out['stock']['owner'] and out[m]['train_schedule']==out['stock']['train_schedule'] for m in out)
 assert out['stock']['coverage_gate']
 assert all(out[m]['initial_rows']==out['stock']['initial_rows'] for m in out)
 common={}
 for name in ('role_pairs','order_pairs','phrase_pairs'):
  pm={m:{v['pair']:v for v in x[name] if v['heldout_both']} for m,x in out.items()}
  ids=set.intersection(*(set(v) for v in pm.values()))
  ks=sorted(k for k in ids if all(d[k]['both_qualified'] for d in pm.values()))
  common[name]={'common_qualified_ids':ks,'n':len(ks),'arms':{m:{'both_exact':sum(d[k]['both_exact'] for k in ks),'both_applied':sum(d[k]['both_applied'] for k in ks),'same_query':sum(d[k]['same_query'] for k in ks),'same_presented':sum(d[k]['same_presented'] for k in ks),'same_feature':sum(d[k]['same_feature'] for k in ks),'pairs':[d[k] for k in ks]} for m,d in pm.items()}}
 out['common_qualified']=common
# Full initial rows are used for gate but already present in compressed raw.
for m in modes:out[m].pop('initial_rows')
print(json.dumps(out,indent=2,allow_nan=False))
