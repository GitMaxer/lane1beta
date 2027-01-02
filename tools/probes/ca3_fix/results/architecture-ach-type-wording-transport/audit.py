import json,gzip,sys,collections,math
from pathlib import Path
W=Path(sys.argv[1]);root=Path(__file__).parent.parent/'architecture-ach-type-moderate';out={}
for s in (2237,2239):
 tag=f'{s}-color';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';h=list(map(json.loads,gzip.open(root/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')));assert all(n[0]['owner'][k]==h[0]['owner'][k] for k in ('W','bank','clock','ach')) and n[0]['cases']==h[0]['cases'];assert next(z for z in n if z['stage']=='initial_gate')['raw_exact']==32;tr=[z for z in n if z['stage']=='train'];ht=[z for z in h if z['stage']=='train'];assert len(tr)==8 and [z['schedule']for z in tr]==[z['schedule']for z in ht]
 def stat(rows):
  g=collections.defaultdict(list)
  for z in rows:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
  assert len(rows)==32 and len(g)==16 and all(len(v)==2 for v in g.values())
  pairs={}
  for k,v in g.items():
   a,b=sorted(v,key=lambda z:z['ctx']);x,y=a['actual_first_read'],b['actual_first_read'];assert x['W_pair_sha']==y['W_pair_sha'] and x['code_ids']==y['code_ids']
   available=x['eventful']and y['eventful'];dx=[b-a for a,b in zip(x['read'],y['read'])];l2=math.sqrt(sum(t*t for t in dx));w=x['W_difference'];dd=sum(a*b for a,b in zip(dx,w));d0=x['actual_contrast'];d1=y['actual_contrast']
   # Direct actual score contrast is primary; detached vector projection only if verified against actual pair logits.
   qualified=available and max(x['dot_max_error'],y['dot_max_error'])<1e-4
   pairs[k]={'both':all(z['row']['exact_eos']for z in v),'available':sum(z['row']['full_rank'][0]['eventful']for z in v),'ach':[z['mods'][0]['ach']if z['mods']else None for z in v],'beta':[z['mods'][0]['beta']if z['mods']else None for z in v],'same_decisions':a['row']['decision_ids']==b['row']['decision_ids'],'same_chosen':a['preps'][0]['chosen_sha']==b['preps'][0]['chosen_sha'],'same_poles':a['preps'][0]['poles']==b['preps'][0]['poles'],'read_l2':l2 if available else None,'contrast_low_high':[d0,d1]if available else None,'contrast_delta':d1-d0 if available else None,'contrast_midpoint':(d0+d1)/2 if available else None,'straddles':d0*d1<0 if available else None,'detached_projection_qualified':qualified,'detached_projection_delta':dd if qualified else None,'actual_winner':[x['actual_winner'],y['actual_winner']]}
  return {'exact':sum(z['row']['exact_eos']for z in rows),'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'both':sum(v['both']for v in pairs.values()),'heldout_both':sum(g[k][0]['row']['split']=='heldout'and v['both']for k,v in pairs.items()),'support':sum(bool(z['mods']and z['mods'][0]['identity_supported'])for z in rows),'pairs':pairs}
 rows=[z for z in n if z['stage']=='free'];assert len(rows)==192 and sum(z['stage']=='state_restore'and z['exact']for z in n)==12
 panels={label:stat([z for z in rows if z['label']==label])for label in ('after_training','cross_sensory','cross_full','cross_third','cross_return')}
 hist={z['case']:z for z in h if z['stage']=='free'and z['label']=='after_training'};base={z['case']:z for z in rows if z['label']=='after_training'};assert set(base)==set(hist)
 exact=sum(base[k]['row']==hist[k]['row']for k in base)
 ids={z['key']:z['ids']for z in n[0]['cases']};transport={}
 for lab in ('after_training','cross_sensory','cross_full','cross_third','cross_return'):
  q=[z for z in rows if z['label']==lab];untouched=0;changed=0
  for z in q:
   p=z['preps'][0];m=z['mods'][0];v=p['transport'];assert v['qualified'] and v['original_ids']==ids[z['case']] and m['input_ids']==ids[z['case']]
   mode=m['transport_mode'];view=v['view']
   if mode=='stock' or view==0:
    assert p['native_routed_text_ids']==ids[z['case']] and m['actual_sensory_ids']==ids[z['case']]
    untouched+=z['row']==base[z['case']]['row']
   else:
    changed+=1;assert m['actual_sensory_ids']==v['transported_ids']
    assert p['native_routed_text_ids']==(ids[z['case']]if mode=='sensory'else v['transported_ids'])
  transport[lab]={'changed':changed,'untouched_raw_exact':untouched}
 assert transport['cross_return']['untouched_raw_exact']==32
 out[tag]={'free':192,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'historical_final_raw_exact':exact,'historical_train_parity':[{'wave':a['wave'],'W_exact':a['after']['W']==b['after']['W'],'bank_exact':a['after']['bank']==b['after']['bank'],'credits_exact':a['credits']==b['credits']}for a,b in zip(tr,ht)],'transport':transport,'panels':panels,'guard':(W/f'{tag}-guard.log').read_text()}

print(json.dumps(out,indent=2))
