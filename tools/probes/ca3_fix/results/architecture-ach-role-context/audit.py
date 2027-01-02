import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);a={}
for s in (2273,2281):
 for arm in ('neutral','sham','color'):
  tag=f'{s}-{arm}';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];assert n[-1]['status']=='complete'
  assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
  t=[z for z in n if z['stage']=='train'];assert len(t)==8 and [z['ctx']for z in t]==[0,1,1,0,1,0,0,1]
  assert all(len(z['schedule'])==12 and len(z['credits'])==24 and z['updates']==sum(c['updated']for c in z['credits'])for z in t)
  restores=[z for z in n if z['stage']=='state_restore'];assert len(restores)==4 and all(z['exact']for z in restores)
  panels={}
  for label in ('initial','after_training'):
   rows=[z for z in n if z['stage']=='free'and z['label']==label];assert len(rows)==48
   g=collections.defaultdict(list);m=collections.defaultdict(lambda:dict(n=0,exact=0,available=0))
   for z in rows:
    r=z['row'];assert r['full_rank'][0]['full_vocabulary_count']==50257
    g[r['pair']].append(z);d=m['crossed'if r['pair'].split('-')[1].endswith(('_p2','_p3'))else r['split']];d['n']+=1;d['exact']+=bool(r['exact_eos']);d['available']+=bool(r['full_rank'][0]['eventful'])
   pairs=[]
   for k,rr in g.items():
    assert len(rr)==2
    l,h=sorted(rr,key=lambda z:z['ctx']);assert l['row']['target']!=h['row']['target']
    ml,mh=l['mods'],h['mods']
    if ml and mh:assert ml[0]['input_ids']==mh[0]['input_ids'] and ml[0]['source_identity']==mh[0]['source_identity']
    if k.startswith('train'):assert ml and mh and ml[0]['identity_supported'] and mh[0]['identity_supported']
    pairs.append({'pair':k,'crossed':k.split('-')[1].endswith(('_p2','_p3')),'both_exact':l['row']['exact_eos']and h['row']['exact_eos'],'levels':[ml[0]['ach']if ml else None,mh[0]['ach']if mh else None],
                  'beta':[ml[0]['beta']if ml else None,mh[0]['beta']if mh else None],'same_raw':l['preps'][0]['raw_sha']==h['preps'][0]['raw_sha'],
                  'same_chosen':l['preps'][0]['chosen_sha']==h['preps'][0]['chosen_sha'],'same_poles':l['preps'][0]['poles']==h['preps'][0]['poles'],
                  'same_decisions':l['row']['decision_ids']==h['row']['decision_ids'],'identity_supported':[bool(ml and ml[0]['identity_supported']),bool(mh and mh[0]['identity_supported'])],'source_identity':ml[0]['source_identity']if ml else None})
   panels[label]={'metrics':m,'pairs':pairs}
  a[tag]={'start':n[0],'schedule':[z['schedule']for z in t],'free':sum(z['stage']=='free'for z in n),'eval_ticks':sum(z['row']['physical_ticks']for z in n if z['stage']=='free'),'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'panels':panels,'guard':(W/f'{tag}-guard.log').read_text()}
for s in (2273,2281):
 b=a[f'{s}-neutral']
 for arm in ('sham','color'):
  d=a[f'{s}-{arm}'];assert b['start']['source_fit']==d['start']['source_fit'] and b['start']['cases']==d['start']['cases'] and b['start']['owner']==d['start']['owner'] and b['schedule']==d['schedule']
print(json.dumps(a,indent=2,allow_nan=False))
