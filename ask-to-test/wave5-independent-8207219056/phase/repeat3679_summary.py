"""Posthoc summary from fixed successful repeat, no additional owner."""
import json,sys,hashlib,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
EXPECTED='43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e'
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED
pan=defaultdict(list);live=defaultdict(list);teachers=defaultdict(list);terms={}
for l in p.open():
 r=json.loads(l);a=r.get('credit_arm','')
 if r['stage']=='panel':pan[(a,r['tag'])].append(r)
 if r['stage']=='live_W':live[a].append(r)
 if r['stage']=='teacher_prefix':teachers[a].append(r)
 if r['stage']=='actual_terminal_W_delta':terms[a]=r
out=dict(source_sha256=EXPECTED,free_panels=sum(len(xs)for xs in pan.values()),free_ticks=sum(x['actual']['physical_ticks']for xs in pan.values()for x in xs),arms={})
for a in ['slack_capped','phase_capped','sham_capped']:
 x=dict(delta_norm=terms[a]['delta_norm'],protected_span_score_change_norm=terms[a]['protected_span_score_change_norm'],panels={})
 for tag in ('final-A','final-B'):
  xs=pan[(a,tag)]
  assert len(xs)==24
  x['panels'][tag]=dict(exact=sum(z['exact']for z in xs),eventful=sum(z['ranks'][0]['eventful']for z in xs),first_correct=sum(z['ranks'][0].get('winner')==z['expected'][0]for z in xs),natural_eos=sum(z['actual']['learned_eos']for z in xs),immediate_eos=sum(z['actual']['immediate_eos']for z in xs),predictions=Counter(','.join(map(str,z['actual']['decision_ids']))for z in xs),exact_label_counts=Counter(z['expected'][0]for z in xs if z['exact']))
 x['meaningful_writes_gt_1e_6']=Counter(z['role']for z in live[a]if z['applied_native_norm']>1e-6)
 if a!='slack_capped':
  on=[z['phase_error']for z in live[a]if z['role']=='ONSET' and z['scored']]
  x['actual_cosine_median']=statistics.median(z['actual_cosine']for z in on)
  if a=='sham_capped':
   x['max_local_angle_match_error']=max(abs(z['actual_cosine']-z['matched_cosine'])for z in on)
   x['max_local_norm_match_rel_error']=max(abs(z['sham_norm']/z['native_norm']-1)for z in on)
 x['native_teacher_prefix_STOP']=dict(n=len(teachers[a]),correct=sum(z['actual']['termination']['correct'] is True for z in teachers[a]),unavailable=sum(z['actual']['termination']['correct'] is None for z in teachers[a]))
 x['false_negative_authority']=sum(any(w['stage']=='scoped_selected_row' and w['authority']for w in z['scoped'])for z in pan[(a,'negative')])
 out['arms'][a]=x
Path(sys.argv[2]).write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(out,indent=2))
