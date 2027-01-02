"""Audit exact same-owner read-space span comparison and detached cross geometry."""
import sys,json,collections,statistics
from pathlib import Path
root=Path(sys.argv[1]);prior=Path(sys.argv[2])
def load(p):return [json.loads(l)for l in p.read_text().splitlines()]
r=load(root/'seed1883-native.jsonl');c=load(root/'seed1883-credit.jsonl');hist=load(prior)
final=r[-1];assert final['stage']=='summary' and final['status']=='complete' and 'exit 0'in(root/'seed1883.guard').read_text()
assert r[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
gate=next(x for x in r if x['stage']=='A_gate');assert gate['passed'] and gate['owner']==final['owner']
free=[x for x in r if x['stage']=='free'];train=[x for x in r if x['stage']=='train'];restores=[x for x in r if x['stage']=='restore'];assert all(x['exact']for x in restores)
pr={(x['label'],x['case']):x['row']for x in hist if x['stage']=='free'}
pre={x['case']:x['row']for x in free if x['label']=='after_A360'};assert len(pre)==16
refs=[v for v in c if v['stage']=='native_train_reference'];assert len(refs)==8 and all(v['case'].startswith('A-train-')for v in refs)
bases=[v for v in c if v['stage']=='basis'];assert len(bases)==2 and bases[0]['teacher_count']==bases[1]['teacher_count'] and bases[1]['native_train_count']==8
out={'summary':final,'total_free':len(free),'eval_ticks':sum(x['row']['physical_ticks']for x in free),'train_ticks':sum(x['ticks']for x in train),'updates':sum(y['updated']for x in train for y in x['credits']),'restores':len(restores),'native_train_references':refs,'bases':bases,'arms':{}}
for arm in ('teacher-only','teacher+native-train-read'):
 assert {x['case']:x['row']for x in free if x['label']=='preB_repeat'and x['arm']==arm}==pre
 g=next(x for x in r if x['stage']=='same_owner_gate' and x['arm']==arm);rr=next(x for x in r if x['stage']=='arm_restore'and x['arm']==arm)
 assert g['exact_raw']==16 and g['owner_exact'] and rr['exact'] and g['owner']==rr['owner']==gate['owner']
 aa={};out['arms'][arm]=aa
 for dose in (120,240,360):
  label=f'after_B{dose}';rows=[x for x in free if x['label']==label and x['arm']==arm];assert len(rows)==16
  cr=[x for x in c if x['arm']==arm and x['stage']=='learn' and x['wave']==3+dose//120];assert len(cr)==24
  up=[x for x in cr if x['updated']];assert all(x['eventful']and x['bound']and x['change']for x in up)
  for v in up:
   ch=v['change'];f=1.
   if v['role']=='CONTINUE'and ch['original_norm']>0 and ch['residual_norm']>0:f=min(4.,max(1.,(ch['original_norm']/ch['residual_norm'])**2))
   assert abs(ch['factor']-f)<1e-6 and (not ch['skip']or(v['role']=='STOP'and v['pre']['winner']==50256 and ch['applied']==0))
  drift=next(v for v in c if v['arm']==arm and v['stage']=='span_audit' and v['wave']==3+dose//120);assert drift['representation_exact']
  x=[v for v in r if v['stage']=='cross'and v['arm']==arm and v['label']==label];assert len(x)==16
  z={'native_scored':len(up),'W_delta_sum':sum(v['change']['applied']for v in up),'skipped_STOP':sum(v['change']['skip']for v in up),'prior_historical_raw_exact':sum(pr.get((v['label'],v['case']))==v['row']for v in rows),'span_audit':drift,'cross_qualified':sum(v['status']=='qualified'for v in x),'cross_rows':x,'families':{},'role':{}}
  for kind in ('CONTINUE','STOP'):
   h=[v for v in up if v['role']==kind]
   z['role'][kind]={'n':len(h),'margin_mean':statistics.mean(v['pre']['margin']for v in h)if h else None,'same_read_post_rank1':sum(v['post_same_read']['rank']==1 for v in h),'W_delta_sum':sum(v['change']['applied']for v in h),'gain_mean':statistics.mean(v['change']['factor']for v in h)if h else None,'cap_hits':sum(v['change']['factor']==4 for v in h),'live_r_below_half':sum(v['change']['original_norm']>0 and v['change']['residual_norm']/v['change']['original_norm']<.5 for v in h),'live_r_mean':statistics.mean(v['change']['residual_norm']/v['change']['original_norm']for v in h if v['change']['original_norm']>0)if h and any(v['change']['original_norm']>0 for v in h)else None}
  for family in ('A','B'):
   fs=[v['row']for v in rows if v['row']['family']==family];qs=[v for v in x if v['case'].startswith(family)and v['status']=='qualified']
   z['families'][family]={'exact':sum(v['exact_eos']for v in fs),'heldout_exact':sum(v['exact_eos']and v['split']=='heldout'for v in fs),'available':sum(v['full_rank'][0]['eventful']for v in fs),'cross_rank1':{k:sum(v['scores'][k]['rank']==1 for v in qs)for k in ('Wpre_Rpre','Wpre_Rpost','Wpost_Rpre','Wpost_Rpost')},'cross_n':len(qs),'per_target_exact':{color:sum(v['exact_eos']for v in fs if v['case_id'].endswith('-'+color))for color in (('tan','red')if family=='A'else('blue','pink'))},'same_frozen_post_read_geometry':{name:{'n':len(qs),'r_mean':statistics.mean(v['geometry'][name]['post']['residual_fraction']for v in qs)if qs else None,'r_below_half':sum(v['geometry'][name]['post']['residual_fraction']<.5 for v in qs),'mean_ideal_alignment_at_cap':statistics.mean(min(1.,4*v['geometry'][name]['post']['residual_fraction']**2)for v in qs)if qs else None}for name in ('teacher-only','teacher+native-train-read')},'rows':[{'case':v['case_id'],'decision_ids':v['decision_ids'],'exact':v['exact_eos'],'first_eventful':v['full_rank'][0]['eventful'],'first_rank':v['full_rank'][0]['rank'],'first_margin':v['full_rank'][0]['margin']}for v in fs]}
  aa[str(dose)]=z
out['historical_preB_raw_exact']=sum(pr.get((x['label'],x['case']))==x['row']for x in free if x['label']in ('initial','after_A360'))
print(json.dumps(out,indent=2,allow_nan=False))
