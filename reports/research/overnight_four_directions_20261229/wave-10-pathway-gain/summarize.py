import json,sys,collections
from pathlib import Path
import numpy as np
def flat(x):return np.array(x).flatten()
def sim(a,b):
 a=flat(a);b=flat(b)
 return float(1.-np.mean(a!=b))
def cos(a,b):
 a=flat(a);b=flat(b);d=np.linalg.norm(a)*np.linalg.norm(b)
 return float(a@b/d) if d>1e-12 else 0.
def auc(pos,neg):
 # high means positive; ties half
 return float(sum(a>b for a in pos for b in neg)+.5*sum(a==b for a in pos for b in neg))/(len(pos)*len(neg))
def primary(path):
 d=json.loads(path.read_text());rows=d['rows'];index={(r['seed'],r['source'],r['state'],r['noise'],r['arm']):r for r in rows};assert len(index)==len(rows)
 keys=sorted({k[:-1] for k in index});seeds=sorted({k[0] for k in keys});N=len(d['sources'])
 refs={t['seed']:[x['pattern'] for x in t['records'] if x['epoch']==3] for t in d['training']}
 neutral={s:[index[s,i,'mid',0.,'stock']['vectors']['ca3'] for i in range(N)] for s in seeds}
 out=dict(physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],rows=len(rows),known_sources=N,unknown_sources=len(d['unknown']),arms={},pairs={})
 for arm in ('stock','parity','fixed_dwell','weak','wide'):
  pr=[(index[*k,'stock'],index[*k,arm]) for k in keys]
  # actual causal upstream invariance at one native physical tick
  assert all(a['input_sha']==b['input_sha'] and a['chem']==b['chem'] and a['relay']['sha']==b['relay']['sha'] and a['recurrence']['cue_sha']==b['recurrence']['cue_sha'] for a,b in pr)
  assert all(a['sha'][ch]==b['sha'][ch] for a,b in pr for ch in ('ec','ec_gated','dg','context'))
  if arm=='parity':assert all(a['sha']==b['sha'] and a['recurrence']['metrics']==b['recurrence']['metrics'] and a['mismatch']==b['mismatch'] for a,b in pr)
  out['pairs'][arm]=dict(count=len(pr),changed={ch:sum(a['sha'][ch]!=b['sha'][ch] for a,b in pr) for ch in pr[0][0]['sha']},changed_mismatch=sum(a['mismatch']!=b['mismatch'] for a,b in pr),changed_novelty=sum(a['novelty_da']!=b['novelty_da'] for a,b in pr),mean_hamming=float(np.mean([1-sim(a['vectors']['ca3'],b['vectors']['ca3']) for a,b in pr])))
  rr=[index[*k,arm] for k in keys]
  for state in ('low','mid','high'):
   for noise in (0.,.20):
    r0=[r for r in rr if r['state']==state and r['noise']==noise and r['source']<N];known={}
    for mode in ('learned','neutral'):
     scoring=refs if mode=='learned' else neutral
     margins=[];cue_margins=[];gain=[];self_scores=[]
     for r in r0:
      target=r['source'];bank=scoring[r['seed']]
      outsim=[sim(r['vectors']['ca3'],x) for x in bank];cue=[sim(r['recurrence']['prepattern'],x) for x in bank]
      margins.append(outsim[target]-max(outsim[:target]+outsim[target+1:]));cue_margins.append(cue[target]-max(cue[:target]+cue[target+1:]));gain.append(outsim[target]-cue[target]);self_scores.append(outsim[target])
     known[mode]=dict(n=len(r0),top1=sum(x>1e-8 for x in margins),cue_top1=sum(x>1e-8 for x in cue_margins),mean_margin=float(np.mean(margins)),min_margin=min(margins),mean_completion_gain=float(np.mean(gain)),mean_target_similarity=float(np.mean(self_scores)))
    out['arms'][arm+':'+state+':'+str(noise)]=known
  known0=[r for r in rr if r['source']<N and r['noise']==0];unknown=[r for r in rr if r['source']>=N]
  out['arms'][arm+':novelty']=dict(known=len(known0),unknown=len(unknown),known_alert=sum(r['novelty_da']>0 for r in known0),unknown_alert=sum(r['novelty_da']>0 for r in unknown),mismatch_range=[min(r['mismatch'] for r in rr),max(r['mismatch'] for r in rr)],mismatch_auc=auc([r['mismatch'] for r in unknown],[r['mismatch'] for r in known0]),assoc_rms_max=max(r['recurrence']['metrics']['assoc_drive_rms'] for r in rr))
 out['polarity_control']={}
 for noise in (0.,.20):
  rr=[r for r in rows if r['arm']=='stock' and r['source']<N and r['noise']==noise]
  overlaps=[];fliprank=absrank=flips=0
  for r in rr:
   a=flat(r['vectors']['ca3']);cue=flat(r['recurrence']['prepattern']);bank=refs[r['seed']];i=r['source']
   sign=float(np.mean((2*a-1)*(2*cue-1)));overlaps.append(sign);b=1-a if sign<0 else a;flips+=sign<0
   scores=[sim(b,x) for x in bank];fliprank+=scores[i]>max(scores[:i]+scores[i+1:])
   scores=[abs(float(np.mean((2*a-1)*(2*flat(x)-1)))) for x in bank];absrank+=scores[i]>max(scores[:i]+scores[i+1:])
  out['polarity_control'][str(noise)]=dict(n=len(rr),negative_overlap=int(flips),mean_signed_overlap=float(np.mean(overlaps)),offline_flip_top1=int(fliprank),offline_abs_top1=int(absrank))
 return out
def ca1(path):
 d=json.loads(path.read_text());rows=d['rows'];out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],seeds={})
 for seed in sorted({r['seed'] for r in rows}):
  rs=[r for r in rows if r['seed']==seed];train=next(x for x in d['training'] if x['seed']==seed);out['seeds'][str(seed)]={}
  for state in ('low','mid','high','all'):
   k=[r for r in rs if r['known'] and r['noise']==0. and (state=='all' or state==r['state'])];n=[r for r in rs if not r['known'] and (state=='all' or state==r['state'])];noisy=[r for r in rs if r['known'] and r['noise']!=0. and (state=='all' or state==r['state'])]
   out['seeds'][str(seed)][state]=dict(threshold=train['threshold'],known=len(k),unknown=len(n),known_native_alert=sum(r['native_da']>0 for r in k),unknown_native_alert=sum(r['native_da']>0 for r in n),known_candidate_alert=sum(r['candidate_alert'] for r in k),unknown_candidate_alert=sum(r['candidate_alert'] for r in n),noisy_known=len(noisy),noisy_candidate_alert=sum(r['candidate_alert'] for r in noisy),native_auc=auc([r['native_mismatch'] for r in n],[r['native_mismatch'] for r in k]),candidate_auc=auc([r['candidate_residual'] for r in n],[r['candidate_residual'] for r in k]),native_mismatch_range=[min(r['native_mismatch'] for r in k+n),max(r['native_mismatch'] for r in k+n)],candidate_residual_range=[min(r['candidate_residual'] for r in k+n),max(r['candidate_residual'] for r in k+n)],native_probe_counts=dict(collections.Counter(r['native_probes'] for r in k+n)))
 return out
def assoc(path):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['source'],r['state'],r['noise'],r['arm']):r for r in rows};keys=sorted({k[:-1] for k in idx});refs={r['seed']:r['refs'] for r in d['training']};out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],physical_ca3_writes=d['physical_ca3_writes'],detached_assoc_writes=d['detached_assoc_writes'],results={})
 for arm in ('stock','weak','wide','all_memory'):
  pp=[(idx[*k,'stock'],idx[*k,arm]) for k in keys]
  assert all(a['input_sha']==b['input_sha'] and a['ec_sha']==b['ec_sha'] and a['dg_sha']==b['dg_sha'] and a['trace']['cue_sha']==b['trace']['cue_sha'] for a,b in pp)
  for state in ('low','mid','high'):
   for noise in (0.,.20):
    rs=[b for a,b in pp if b['state']==state and b['noise']==noise];m=[];m_all=[];source_target=[];target_scores=[]
    for r in rs:
     ref=refs[r['seed']];value=[sim(r['ca3'],x) for x in ref];t=r['target'];m.append(value[t]-max(value[j] for j in range(4,8) if j!=t));m_all.append(value[t]-max(value[j] for j in range(8) if j!=t));source_target.append(value[t]-value[r['source']]);target_scores.append(value[t])
    out['results'][arm+':'+state+':'+str(noise)]=dict(n=len(rs),unique_target_among_targets=sum(x>1e-8 for x in m),unique_target_all=sum(x>1e-8 for x in m_all),target_over_source=sum(x>1e-8 for x in source_target),mean_target_similarity=float(np.mean(target_scores)),mean_margin=float(np.mean(m_all)),assoc_drive_mean=float(np.mean([r['trace']['assoc_drive'] for r in rs])))
 return out
def stable(path):
 d=json.loads(path.read_text());out=dict(physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],seeds={})
 for run in d['runs']:
  r=run['rows'];k=[x for x in r if x['known'] and x['noise']==0];n=[x for x in r if not x['known']];noisy=[x for x in r if x['known'] and x['noise']!=0]
  seed=str(run['seed']);out['seeds'][seed]={}
  native_cal=sorted(x['native_mismatch'] for x in run['calibration']);t=native_cal[min(len(native_cal)-1,int(np.ceil(.95*len(native_cal)))-1)]
  for mode in ('native','native_cal','ca3','ec_subspace'):
   def sc(x):return x['native_mismatch'] if mode.startswith('native') else x['score'][mode]
   def alert(x):return x['native_da']>0 if mode=='native' else sc(x)>t if mode=='native_cal' else x['alert'][mode]
   out['seeds'][seed][mode]=dict(known=len(k),unknown=len(n),noisy=len(noisy),known_alert=sum(alert(x) for x in k),unknown_alert=sum(alert(x) for x in n),noisy_alert=sum(alert(x) for x in noisy),auc=auc([sc(x) for x in n],[sc(x) for x in k]),threshold=t if mode=='native_cal' else run['thresholds'].get(mode))
 return out
def budget(path):
 d=json.loads(path.read_text());rows=[r for x in d['runs'] for r in x['rows']];out=dict(physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],local_stores=d['local_stores'],rows=len(rows),arms={})
 for mode in ('stock','fixed2','percentile','ne','progressive'):
  k=[x['results'][mode] for x in rows if x['known']];n=[x['results'][mode] for x in rows if not x['known']];rr=k+n
  out['arms'][mode]=dict(known=len(k),unknown=len(n),top1=sum(bool(x['top_episode_ids']) and x['top_episode_ids'][0]==x['target'] for x in k),top5=sum(x['target'] in x['top_episode_ids'] for x in k),admitted=sum(x['admitted']==x['target'] for x in k),unknown_admitted=sum(x['admitted'] is not None for x in n),mean_inspected=float(np.mean([x['inspected_records'] for x in rr])),total_inspected=sum(x['inspected_records'] for x in rr),probes=dict(collections.Counter(x['n_probes_used'] for x in rr)),fallbacks=sum(x.get('fallback',False) for x in rr))
 return out
def coordinate(path,prior):
 d=json.loads(path.read_text());rows=d['rows'];idx={(r['seed'],r['source'],r['state'],r['noise'],r['arm']):r for r in rows};keys=sorted({k[:-1] for k in idx});refs={r['seed']:r['refs'] for r in d['training']};old={(r['seed'],r['source'],r['state'],r['noise']):r for r in json.loads(prior.read_text())['rows'] if r['arm']=='stock' and r['source']<8}
 matched=[(idx[*k,'stock'],old[k]) for k in keys if k in old];assert all(a['input_sha']==b['input_sha'] and a['ca3_sha']==b['recurrence']['ca3_sha'] and a['trace']['cue_sha']==b['recurrence']['cue_sha'] for a,b in matched)
 out=dict(rows=len(rows),physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],original_baseline_exact=len(matched),results={})
 for group,ss in (('original',(117,118)),('new',(129,130))):
  for arm in ('stock','center','bipolar','init_only','bipolar_gain'):
   pairs=[(idx[*k,'stock'],idx[*k,arm]) for k in keys if k[0] in ss]
   assert all(a['input_sha']==b['input_sha'] and a['ec_sha']==b['ec_sha'] and a['dg_sha']==b['dg_sha'] and a['trace']['cue_sha']==b['trace']['cue_sha'] for a,b in pairs)
   for state in ('low','mid','high','all'):
    for noise in (0.,.20):
     rs=[b for a,b in pairs if b['noise']==noise and (state=='all' or state==b['state'])]
     margins=[];base=[];completion=[];self_scores=[];signed=[]
     for r in rs:
      bank=refs[r['seed']];i=r['source'];a=[sim(r['ca3'],v) for v in bank];b=[sim(r['trace']['cue_pattern'],v) for v in bank]
      margins.append(a[i]-max(a[:i]+a[i+1:]));base.append(b[i]-max(b[:i]+b[i+1:]));completion.append(a[i]-b[i]);self_scores.append(a[i]);signed.append(float(np.mean((2*flat(r['ca3'])-1)*(2*flat(r['trace']['cue_pattern'])-1))))
     out['results'][group+':'+arm+':'+state+':'+str(noise)]=dict(n=len(rs),unique_top1=sum(x>1e-8 for x in margins),feedforward_top1=sum(x>1e-8 for x in base),mean_margin=float(np.mean(margins)),mean_completion_gain=float(np.mean(completion)),mean_target_similarity=float(np.mean(self_scores)),negative_polarity=sum(x<0 for x in signed),mean_signed_overlap=float(np.mean(signed)))
 return out
def actuation(path,consumer=False):
 d=json.loads(path.read_text());runs=[d] if consumer else d['runs'];rows=[r for x in runs for r in x['rows']];idx={(r['seed'],r['source'],r['state'],r['noise'],r['arm']):r for r in rows};pairs=[(a,idx[*k[:-1],'graded']) for k,a in idx.items() if k[-1]=='stock']
 assert all(a['input_sha']==b['input_sha'] and a['rec']==b['rec'] and a['bundle']['before']==b['bundle']['before'] and a['context_sha']==b['context_sha'] for a,b in pairs)
 out=dict(physical_ticks=d['physical_ticks'],local_ca3_writes=d['local_ca3_writes'],pairs=len(pairs),actual_da_changed=sum(a['bundle']['after']['da_phasic']!=b['bundle']['after']['da_phasic'] for a,b in pairs),ne_changed=sum(a['bundle']['after']['ne']!=b['bundle']['after']['ne'] for a,b in pairs),changed={k:sum(a[k]!=b[k] for a,b in pairs) for k in ('router_sha','mesh_sha','spike_sha')},groups={})
 for seed in sorted({a['seed'] for a,b in pairs}):
  for group in ('exact','noisy','unknown'):
   p=[(a,b) for a,b in pairs if a['seed']==seed and (a['known'] and a['noise']==0 if group=='exact' else a['known'] and a['noise']!=0 if group=='noisy' else not a['known'])]
   out['groups'][str(seed)+':'+group]=dict(n=len(p),stock_alert=sum(a['actual_burst']>0 for a,b in p),graded_alert=sum(b['actual_burst']>0 for a,b in p),graded_range=[min(b['actual_burst'] for a,b in p),max(b['actual_burst'] for a,b in p)])
 if consumer:
  assert all(r['actual_cortical_da']['da_phasic']==r['bundle']['after']['da_phasic'] for r in rows)
  out['verified_actual_cortical_consumer']=len(rows)
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);out={}
 if (p/'receipt.json').exists():out['primary']=primary(p/'receipt.json')
 if (p/'ca1_receipt.json').exists():out['ca1']=ca1(p/'ca1_receipt.json')
 for name,fn in (('assoc',assoc),('stable',stable),('budget',budget)):
  if (p/(name+'_receipt.json')).exists():out[name]=fn(p/(name+'_receipt.json'))
 if (p/'coordinate_receipt.json').exists():out['coordinate']=coordinate(p/'coordinate_receipt.json',p/'receipt.json')
 if (p/'actuation_receipt.json').exists():out['actuation']=actuation(p/'actuation_receipt.json')
 if (p/'consume_receipt.json').exists():out['consume']=actuation(p/'consume_receipt.json',True)
 out['total_physical_ticks']=sum(x['physical_ticks'] for x in out.values())
 (p/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
