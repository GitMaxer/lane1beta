"""Post-hoc descriptive decomposition of actual first scores, not a native intervention."""
import gzip,json,sys,statistics as st
from collections import defaultdict
from pathlib import Path
out={}
for path in map(Path,sys.argv[1:]):
 r=list(map(json.loads,gzip.open(path,'rt')))
 assert r[-1]['status']=='complete'
 cases={v['key']:v for v in r[0]['cases']}
 F={v['case']:v for v in r if v['stage']=='phase_first_read'}
 assert cases.keys()==F.keys()
 free={v['case']:v for v in r if v['stage']=='free' and v['label']=='after_training'}
 assert free.keys()==F.keys()
 groups=defaultdict(list)
 for k,v in F.items():groups[cases[k]['pair']].append(k)
 assert len(groups)*2==len(cases)
 rows=[]
 for g,ks in groups.items():
  assert len(ks)==2 and len({cases[k]['target'] for k in ks})==2 and len({(cases[k]['family'],cases[k]['split'],cases[k]['role']) for k in ks})==1
  lo,hi=sorted(ks,key=lambda k:cases[k]['target']);a,b=F[lo],F[hi]
  assert a['known_ids']==b['known_ids'] and a['known_ids'][:2]==[a['target'],b['target']] and a['known_ids'][-1]==50256
  row={'pair':g,'split':cases[lo]['split'],'family':cases[lo]['family'],'role':cases[lo]['role'],'low':a['target'],'high':b['target'],'available':a['eventful'] and b['eventful']}
  assert cases[lo]['ids']!=cases[hi]['ids']
  pa,pb=free[lo]['preps'],free[hi]['preps'];assert len(pa)==len(pb)==1
  row['collision']={'source_bpe_distinct':True,'raw_query_sha_equal':pa[0]['raw_sha']==pb[0]['raw_sha'],'chosen_sha_equal':pa[0]['chosen_sha']==pb[0]['chosen_sha'],'poles_sha_equal':pa[0]['poles']==pb[0]['poles'],'q_sha_equal':a['cue']['components']['q_vec']['sha']==b['cue']['components']['q_vec']['sha'],'syntax_sha_equal':a['cue']['components']['syntax_query']['sha']==b['cue']['components']['syntax_query']['sha'],'actual_presented_sha_equal':a['cue']['transmitted']['sha']==b['cue']['transmitted']['sha'],'decoder_sha_equal':a['feature_sha']==b['feature_sha'],'score_equal':a['known_scores']==b['known_scores'],'actual_first_winner_equal':a['winner']==b['winner']}
  if row['available']:
   d_lo=a['known_scores'][1]-a['known_scores'][0];d_hi=b['known_scores'][1]-b['known_scores'][0]
   row.update(d_lo=d_lo,d_hi=d_hi,center=(d_lo+d_hi)/2,correct_halfcontrast=(d_hi-d_lo)/2,content_order_correct=d_hi>d_lo,native_content_pair_rank_correct=d_lo<0<d_hi)
  rows.append(row)
 tr=[z for z in rows if z['split']=='train' and z['available']]
 # A single scalar training-only center may be diagnostic of transferable global bias,
 # not an allowed correction to the organism and not a prediction of native output/STOP.
 center=st.mean(z['center'] for z in tr) if len(tr)==2 else None
 for z in rows:
  if z['available']:
   z['global_train_center_pair_rank_correct']=z['d_lo']<center<z['d_hi'] if center is not None else None
 def agg(rs):
  av=[z for z in rs if z['available']]
  return {'n':len(rs),'available':len(av),'correct_content_order':sum(z['content_order_correct'] for z in av),'actual_pair_target_vs_other':sum(z['native_content_pair_rank_correct'] for z in av),'train_center_detached_pair_target_vs_other':sum(z['global_train_center_pair_rank_correct'] is True for z in av),'median_center':st.median(z['center'] for z in av) if av else None,'median_correct_halfcontrast':st.median(z['correct_halfcontrast'] for z in av) if av else None}
 out[f"{r[0]['seed']}-{r[0]['mapping']}"]={'train_only_center':center,'train':agg([z for z in rows if z['split']=='train']),'heldout':agg([z for z in rows if z['split']=='heldout']),'heldout_by_family_role':{f'{f}-{role}':agg([z for z in rows if z['split']=='heldout' and z['family']==f and z['role']==role]) for f in ('A','B') for role in (0,1)},'rows':rows}
print(json.dumps(out,indent=2,allow_nan=False))
