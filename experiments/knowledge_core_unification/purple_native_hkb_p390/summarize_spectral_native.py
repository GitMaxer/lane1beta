"""Audit broad frozen-native spectral HKB receipts, not an activation gate."""
import argparse,json,math
from pathlib import Path
from collections import Counter,defaultdict
from . import spectral_memory as spectral
from .spectral_memory import dataset
from .hkb_native import ARMS

def trajectory(r):return tuple(r[k]for k in ('actual','eos','finish','score_trace','window_trace','physical_ticks'))
def summarize(d):
 rs=d.get('results',());classes=d['classes'];assert d['physical_ticks']==sum(r['physical_ticks']for r in rs)
 old_targets,old_contexts=spectral.TARGETS,spectral.CONTEXTS
 try:
  if 'target_identities'in d:spectral.TARGETS=tuple(d['target_identities']);spectral.CONTEXTS=tuple(d['target_contexts'])
  dataset0=dataset(d.get('target_dataset_seed',39111),classes)
 finally:spectral.TARGETS=old_targets;spectral.CONTEXTS=old_contexts
 groups=defaultdict(list);pairs=defaultdict(dict)
 for r in rs:
  groups[(r['phase'],r['group'],r['arm'])].append(r)
  if r['group']in ('new','negative','multiclause'):pairs[(r['phase'],r['group'],r['subject'],r['context'],r['form'],r['uncertain'])][r['arm']]=r
  if r['source_receipt']is not None:
   assert not r['source_receipt']['source_authority']and not r['source_receipt']['execution_permitted']
   if r['source_receipt']['vector_sha']is None:assert not r['cue_applied']
 by={':'.join(g):dict(rows=len(v),correct=sum(r['correct']for r in v),content=sum(r['content_exact']for r in v),eos=sum(r['eos']for r in v),cues=sum(r['cue_applied']for r in v),ticks=sum(r['physical_ticks']for r in v),full_vocab_steps=sum(s['count']==50257 for r in v for s in r['score_trace']))for g,v in groups.items()}
 pair_stats=Counter();classes_stats=defaultdict(Counter)
 for key,p in pairs.items():
  if p.keys()!=set(ARMS):pair_stats['incomplete_pair']+=1;continue
  phase,g,s,c,f,u=key;hd=p['hd256'];flat=p['flat'];valid=hd['source_receipt']['vector_sha']is not None;pos=hd['target']is not None and phase!='initial'
  pair_stats['pairs']+=1
  if valid:
   for arm in ('hd512','flat'):
    other=p[arm]
    pair_stats['valid_hd_flat_comparisons']+=1;pair_stats['exact_hd_flat_trajectories']+=trajectory(other)==trajectory(hd)
    pair_stats['equal_hd_flat_source_vector']+=other['source_receipt']['vector_sha']==hd['source_receipt']['vector_sha']
   if hd['cue_applied']:
    pair_stats['valid_applied']+=1
    sh=p['sham']
    if sh['cue_applied']:
     a=next(x['native_input']for x in hd['applications']if x['status']=='applied');b=next(x['native_input']for x in sh['applications']if x['status']=='applied')
     assert a['base_sha']==b['base_sha']and math.isclose(a['chord'],b['chord'],rel_tol=1e-4,abs_tol=1e-6)and math.isclose(a['angle_cos'],b['angle_cos'],rel_tol=1e-4,abs_tol=1e-6)
     if hd['physical_ticks']==sh['physical_ticks']:
      pair_stats['equal_dose']+=1
      if pos:pair_stats['equal_dose_win']+=hd['correct']and not sh['correct'];pair_stats['equal_dose_reverse']+=sh['correct']and not hd['correct']
     else:pair_stats['unequal_dose']+=1
   else:pair_stats['valid_not_applied']+=1;pair_stats['multi_or_zero_pole_refusals']+=any(a['status']=='multiple_poles'for a in hd['applications'])
  else:
   for arm in ('hd256','hd512','flat','sham'):
    assert not p[arm]['cue_applied']
    pair_stats['no_authority_comparisons']+=1;pair_stats['no_authority_stock_exact']+=trajectory(p[arm])==trajectory(p['stock'])
   if phase!='initial' and hd['target']is None:
    pair_stats['negative_queries']+=1;pair_stats['negative_stock_token']+=bool(p['stock']['actual']);pair_stats['negative_hd_token']+=bool(hd['actual'])
  if pos and g=='new':
   code=(dataset0['values']if phase=='acquire'else dataset0['revised'])[(s,c)]
   for arm,r in p.items():
    cstats=classes_stats[(phase,code,arm)];cstats['rows']+=1;cstats['correct']+=r['correct'];cstats['applied']+=r['cue_applied']
 retain={}
 for phase in ('acquire','final'):
  old={(r['group'],r['source']):r for r in rs if r['phase']=='initial'and r['group']in ('old','A','B')}
  current={(r['group'],r['source']):r for r in rs if r['phase']==phase and r['group']in ('old','A','B')}
  if not current:
   retain[phase]=dict(status='phase_not_sealed',initial=len(old));continue
  retain[phase]=dict(initial=len(old),current=len(current),initial_correct=sum(x['correct']for x in old.values()),prior_correct_retained=sum(old[k]['correct']and r['correct']for k,r in current.items()),exact_whole_trajectories=sum(trajectory(old[k])==trajectory(r)for k,r in current.items()))
 local={};local_by_arm={}
 for kind,keys in [('corrected',[(s,c)for s,c,i,v in dataset0['revise']]),('unrelated',[x for x in sorted(dataset0['values'])if x not in set([(s,c)for s,c,i,v in dataset0['revise']]+list(dataset0['revoked'])+list(dataset0['conflicts']))][:4])]:
  c=Counter();armcounts=defaultdict(Counter)
  for s,c0 in keys:
   for f in (0,1):
    for arm in ARMS:
     a=pairs.get(('acquire','new',s,c0,f,False),{}).get(arm);b=pairs.get(('final','new',s,c0,f,False),{}).get(arm)
     if a is None or b is None:continue
     for cc in (c,armcounts[arm]):
      cc['comparisons']+=1;cc['exact_trajectory']+=trajectory(a)==trajectory(b);cc['both_correct']+=a['correct']and b['correct'];cc['changed_token']+=a['actual']!=b['actual']
  local[kind]=dict(c);local_by_arm[kind]={a:dict(v)for a,v in armcounts.items()}
 return dict(scope='broad frozen native actual sealed result' if 'global_matrix_exact'in d else 'sealed partial phase',seed=d['seed'],classes=classes,physical_ticks=d['physical_ticks'],rows=len(rs),groups=by,paired=dict(pair_stats),by_class={':'.join(map(str,k)):dict(v)for k,v in classes_stats.items()},retention=retain,local=local,local_by_arm=local_by_arm,global_matrix_exact=d.get('global_matrix_exact'),initial_old_exact=d.get('initial_old_exact'),qualification=d.get('qualification'))
def main():
 p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.receipt.read_text())),sort_keys=True,indent=2))
if __name__=='__main__':main()
