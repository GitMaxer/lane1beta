import json,sys,collections,gzip
from pathlib import Path
w=Path(sys.argv[1]);out={};root=Path(__file__).parent.parent/'architecture-ach-role-context'
for seed in (2273,2281):
 for arm in ('color','constant','context'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));assert n[-1]['status']=='complete' and n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
  assert next(z for z in n if z['stage']=='initial_gate')['exact'];t=[z for z in n if z['stage']=='train'];assert len(t)==8 and [z['ctx']for z in t]==[0,1,1,0,1,0,0,1];assert all(len(z['schedule'])==12 and len(z['credits'])==24 and z['updates']==sum(c['updated']for c in z['credits'])for z in t)
  for z in t:
   assert all(x['response_address']['tag'] is None and x['cue']['sparsity']==3*len(set(x['cue']['ids'])) and x['cue']['tag']==(-1 if z['ctx']==0 else 1) if arm=='context'else x['response_address']['tag'] is None and x['cue']['sparsity']==3*len(set(x['cue']['ids'])) and x['cue']['tag']==(None if arm=='color'else 0)for x in z['imprints'])
  restore=[z for z in n if z['stage']=='state_restore'];assert len(restore)==2 and all(z['exact']for z in restore)
  fr=[z for z in n if z['stage']=='free'];assert len(fr)==48 and all(z['row']['full_rank'][0]['full_vocabulary_count']==50257 for z in fr)
  groups=collections.defaultdict(list);counts=collections.defaultdict(lambda:dict(n=0,available=0,exact=0));address_calls=0
  for z in fr:
   r=z['row'];groups[r['pair']].append(z);d=counts['crossed'if r['pair'].split('-')[1].endswith(('_p2','_p3'))else r['split']];d['n']+=1;d['available']+=bool(r['full_rank'][0]['eventful']);d['exact']+=bool(r['exact_eos']);
   for p in z['preps']:
    for a in p['address_calls']:
     assert a['tag']==((-1 if z['ctx']==0 else 1) if arm=='context'else None if arm=='color'else 0) and a['sparsity']==3*len(set(a['ids']));address_calls+=1
  pairs=[]
  for k,v in groups.items():
   assert len(v)==2;lo,hi=sorted(v,key=lambda z:z['ctx']);lp,hp=lo['preps'][0],hi['preps'][0];assert lo['row']['target']!=hi['row']['target'] and lp['raw_sha']==hp['raw_sha']
   la,ha=lp['address_calls'],hp['address_calls'];pairs.append({'pair':k,'both_event':lo['row']['full_rank'][0]['eventful']and hi['row']['full_rank'][0]['eventful'],'both_exact':lo['row']['exact_eos']and hi['row']['exact_eos'],'same_cue':lp['chosen_sha']==hp['chosen_sha'],'same_address':[x['sha']for x in la]==[x['sha']for x in ha],'same_poles':lp['poles']==hp['poles'],'same_pole_indices':lp['selected_pole_indices']==hp['selected_pole_indices'],'same_decisions':lo['row']['decision_ids']==hi['row']['decision_ids'],'address_calls':[len(la),len(ha)]})
  # Historical color native read comparison is scoped to actual source/decisions/ranks and independent acquired owner.
  hist=list(map(json.loads,gzip.open(root/f'{seed}-color-results'/f'{seed}-color-main.jsonl.gz','rt')));hfr=[z for z in hist if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');historical=sum(x['case']==y['case']and x['ctx']==y['ctx']and all(x['row'][k]==y['row'][k]for k in fields)for x,y in zip(fr,hfr))
  out[tag]={'free':48,'eval_ticks':sum(z['row']['physical_ticks']for z in fr),'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'metrics':counts,'pairs':pairs,'address_calls':address_calls,'pole_rows':n[-1]['pole_rows'],'imprints':sum(len(z['imprints'])for z in t),'merged':sum(x['rows_before']==x['rows_after']for z in t for x in z['imprints']),'historical_color_raw_equal':historical,'historical_color_W_equal':n[-1]['owner']['W']==hist[-1]['owner']['W'],'historical_color_bank_equal':n[-1]['owner']['bank']==hist[-1]['owner']['bank'],'initial_owner':n[0]['owner'],'schedule':[z['schedule']for z in t],'guard':(w/f'{tag}-guard.log').read_text()}
for seed in (2273,2281):
 b=out[f'{seed}-color'];assert all(out[f'{seed}-{arm}']['initial_owner']==b['initial_owner'] and out[f'{seed}-{arm}']['schedule']==b['schedule'] for arm in ('constant','context'))
print(json.dumps(out,indent=2,allow_nan=False))
