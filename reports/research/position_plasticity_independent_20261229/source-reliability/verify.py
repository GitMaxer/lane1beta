"""Scalar provenance and policy outcome checks for bounded source reliability."""
import argparse,hashlib,itertools,json,math,statistics
from pathlib import Path
POLICIES=('native','hard0','joint025','joint050','joint075','availability','redundancy','owner','owner_availability')
def load(p):return json.loads(p.read_text())
def verify_pair(r,p,prior_sha,factorial,fact_sha):
 assert r['exact_prior_receipt'] and r['prior_sha256']==prior_sha and r['factorial_reference_sha256']==fact_sha and r['native_W_sha']==p['snapshots'][-1]['state']['W'] and r['policies']==list(POLICIES)
 original={(q['i'],q['history_index'],q['teacher']):q for q in p['snapshots'][-1]['queries']};hard={(q['i'],q['history'],q['teacher']):q for q in factorial['trials'] if q['mask']==3};events={tuple(z['key']):z for z in p['events']};train={(z['case'],z['pos']):z for z in r['train_keys']};assert len(train)==7 and len(r['endpoint_checks'])==12
 for (i,pos),z in train.items():assert z['read_sha']==events[(r['boundary']+1,i,pos)]['read_sha'] and z['target']==events[(r['boundary']+1,i,pos)]['target']
 trials={};by={};extra=0;admits=[];eligible=0;teacher_count=0;gain_checks=0
 for q in r['trials']:
  policy,i,h,t=q['policy'],q['i'],q['history'],q['teacher'];key=(policy,i,h,t);assert key not in trials and policy in POLICIES and (i,h,t) in original;trials[key]=q;extra+=q['ticks'] if policy!='native' else 0
  orig=original[(i,h,t)];z=hard[(i,h,t)]
  if policy=='native':assert q['decisions']==orig['decisions'] and q['complete']==orig['complete'] and [x['score'] for x in q['rows']]==orig['rows'] and q['ticks']==orig['ticks']
  if policy=='hard0':assert q['decisions']==z['decisions'] and q['complete']==z['complete'] and [x['score'] for x in q['rows']]==[x['score'] for x in z['rows']]
  if t:assert len(q['rows'])==len(orig['rows']) and not q['complete']
  for x in q['rows']:
   s=x['score'];assert (s['pos'],s['prefix'],s['logit_sha'],s['read_sha'],s['input_sha'],s['fresh'])==(x['pos'],x['prefix'],x['logit_sha'],x['read_sha'],x['input_sha'],x['fresh']);w=x['weights'];n=x['raw_norms'];assert len(w)==2 and len(n)==3 and all(0<=v<=1 for v in w)
   if policy in ('native','owner'):assert w==[1.,1.]
   elif policy=='hard0':assert w==[0.,0.]
   elif policy.startswith('joint'):assert w==[float(policy[-3:])/100]*2
   elif policy in ('availability','owner_availability'):assert all(abs(v-(1.-.75*min(1.,max(0.,n[2]))))<1e-10 for v in w)
   elif policy=='redundancy':assert all(1/3-1e-6<=v<=1 for v in w)
   assert all(abs(x['effective_norms'][j]-(w[j] if n[j]>0 else 0))<1e-9 for j in (0,1));gain_checks+=1
   ap=x['apical'];assert ap is not None
   if ap['reason']=='eligible_original_owner':eligible+=1
   if ap['admitted']:
    assert policy in ('owner','owner_availability') and ap['native_status']=='below_resonance_threshold' and ap['reason']=='eligible_original_owner' and ap['effective_status']=='unique' and ap['trace_len']>0
    rank=ap['syntax_ranking'];sel=ap['prep']['selected'];assert len(sel)==1 and sel[0]>=0 and rank[0][0]==sel[0]==ap['effective_pole'] and rank[0][1]>=.90 and (len(rank)==1 or rank[0][1]-rank[1][1]>=.02) and ap['effective_resonance']<=rank[0][1]+1e-9 and ap['native_resonance']<ap['threshold']
    admits.append(dict(policy=policy,i=i,history=h,teacher=t,pos=x['pos'],target=s.get('target'),native_resonance=ap['native_resonance'],effective_resonance=ap['effective_resonance'],selected=sel[0],margin=s.get('margin'),fresh=x['fresh']))
   else:assert ap['native_status']==ap['effective_status'] and ap['native_pole']==ap['effective_pole']
   if t:
    tr=train[(i,x['pos'])];assert s['correct_prefix'] and x['training_apical']==tr['apical'] and x['training_raw_norms']==tr['raw_norms'] and x['training_read_sha']==tr['read_sha'];by[(policy,i,h,s['pos'])]=x;teacher_count+=1
 assert len(trials)==len(POLICIES)*12 and extra==r['extra_policy_ticks'] and r['physical_ticks']==r['native_replay_ticks']+extra and r['SLL']==p['scored']
 basefree=[trials[('native',i,h,False)]['complete'] for i in range(2) for h in range(3)];hardfree=[trials[('hard0',i,h,False)]['complete'] for i in range(2) for h in range(3)];keys=[k[1:] for k in by if k[0]=='native'];common=[k for k in keys if all(by[(policy,*k)]['fresh'] for policy in POLICIES)];arms={}
 for policy in POLICIES:
  free=[trials[(policy,i,h,False)] for i in range(2) for h in range(3)];ok=[x['complete'] for x in free];teacher=[by[(policy,*k)] for k in keys];allrows=[x for q in trials.values() if q['policy']==policy for x in q['rows']];arms[policy]=dict(free=sum(ok),short=sum(ok[:3]),long=sum(ok[3:]),free_vector=ok,retained=sum(old and new for old,new in zip(basefree,ok)),new=sum(not old and new for old,new in zip(basefree,ok)),lost=sum(old and not new for old,new in zip(basefree,ok)),hard_retained=sum(old and new for old,new in zip(hardfree,ok)),teacher_positive=sum(x['fresh'] and x['score']['margin']>0 for x in teacher),teacher_physical=sum(x['fresh'] for x in teacher),teacher_rows=len(teacher),teacher_eventless=sum(not x['fresh'] for x in teacher),teacher_margin_common_sum=sum(by[(policy,*k)]['score']['margin'] for k in common),teacher_common_count=len(common),free_eventless=sum(not x['fresh'] for q in free for x in q['rows']),free_scored=sum(x['fresh'] for q in free for x in q['rows']),owner_admits=sum(x['apical']['admitted'] for x in allrows),eligible=sum(x['apical']['reason']=='eligible_original_owner' for x in allrows),ep_weight_mean=statistics.mean(x['weights'][0] for x in allrows),tdr_weight_mean=statistics.mean(x['weights'][1] for x in allrows),free_decisions=[q['decisions'] for q in free])
 failures=[]
 for i,h in itertools.product(range(2),range(3)):
  q=trials[('native',i,h,False)]
  if q['complete']:continue
  bad=next((x for x in q['rows'] if x['score']['correct_prefix'] and x['score'].get('target') is not None and x['score']['argmax']!=x['score']['target']),None)
  if bad is None:continue
  pos=bad['pos'];b=by[('native',i,h,pos)];assert b['logit_sha']==bad['logit_sha'];curve=[]
  for policy in POLICIES:
   x=by[(policy,i,h,pos)];curve.append(dict(policy=policy,margin=x['score']['margin'],fresh=x['fresh'],argmax=x['score']['argmax'],rival=x['score']['rival'],free_complete=trials[(policy,i,h,False)]['complete'],raw_norms=x['raw_norms'],weights=x['weights'],apical=x['apical']))
  failures.append(dict(i=i,history=h,pos=pos,target=bad['score']['target'],train_apical=b['training_apical'],curve=curve))
 return dict(seed=r['seed'],boundary=r['boundary'],physical_ticks=r['physical_ticks'],native_replay_ticks=r['native_replay_ticks'],extra_policy_ticks=r['extra_policy_ticks'],SLL=r['SLL'],trials=len(trials),teacher_observations=teacher_count,gain_checks=gain_checks,common_teacher_count=len(common),owner_admits=admits,eligible_count=eligible,cache=r['cache'],arms=arms,failures=failures)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--factorial',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in (302,304):
  for b in (2,8):
   op=a.online/f'{seed}_{b}_direction.json';fp=a.factorial/f'{seed}_{b}.json';r=load(a.dir/f'{seed}_{b}.json');rows.append(verify_pair(r,load(op),hashlib.sha256(op.read_bytes()).hexdigest(),load(fp),hashlib.sha256(fp.read_bytes()).hexdigest()))
 keys=('free','short','long','retained','new','lost','hard_retained','teacher_positive','teacher_physical','teacher_eventless','teacher_rows','teacher_common_count','teacher_margin_common_sum','free_eventless','free_scored','owner_admits','eligible');arms={policy:{k:sum(r['arms'][policy][k] for r in rows) for k in keys} for policy in POLICIES}
 for p,v in arms.items():v['teacher_margin_common_mean']=v['teacher_margin_common_sum']/max(1,v['teacher_common_count'])
 result=dict(rows=rows,arms=arms,physical_ticks=sum(r['physical_ticks'] for r in rows),native_replay_ticks=sum(r['native_replay_ticks'] for r in rows),extra_policy_ticks=sum(r['extra_policy_ticks'] for r in rows),SLL=sum(r['SLL'] for r in rows),trials=sum(r['trials'] for r in rows),teacher_observations=sum(r['teacher_observations'] for r in rows),gain_checks=sum(r['gain_checks'] for r in rows),common_teacher_count=sum(r['common_teacher_count'] for r in rows),owner_admits=sum(len(r['owner_admits']) for r in rows))
 (a.dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print({k:v for k,v in result.items() if k not in ('rows','arms')})
 for k,v in arms.items():print(k,{k:round(x,6) if isinstance(x,float) else x for k,x in v.items()})
 for r in rows:
  print('pair',r['seed'],r['boundary'],'free',[r['arms'][p]['free'] for p in POLICIES],'owner admits',len(r['owner_admits']),'common',r['common_teacher_count']);print('  short/long',[(r['arms'][p]['short'],r['arms'][p]['long']) for p in POLICIES]);
  for f in r['failures']:
   print('  fail',f['i'],f['history'],f['pos'],f['target'],'margin',[round(z['margin'],5) if z['fresh'] else None for z in f['curve']],'free',[int(z['free_complete']) for z in f['curve']]);z=f['curve'][0]['apical'];print('    prep',z['prep'],'native',z['native_status'],z['native_resonance'],'reason',z['reason'],'syntax',z['syntax_ranking'][:2]);print('    owner',[(z['policy'],z['apical']['admitted'],z['apical']['effective_resonance'],z['apical']['reason']) for z in f['curve'] if z['policy'].startswith('owner')])
