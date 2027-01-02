import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);a={}
for s in tuple(map(int,sys.argv[2:])) or (2381,2383):
 for arm in ('single','dual'):
  tag=f'{s}-{arm}';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];assert n[-1]['status']=='complete'
  assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
  t=[z for z in n if z['stage']=='train'];assert len(t)==8 and [z['ctx']for z in t]==[0,1,1,0,1,0,0,1]
  assert all(len(z['schedule'])==12 and len(z['credits'])==24 and z['updates']==sum(c['updated']for c in z['credits'])for z in t)
  restores=[z for z in n if z['stage']=='state_restore'];assert len(restores)==4 and all(z['exact']for z in restores)
  panels={}
  for label in ('initial','after_training'):
   rows=[z for z in n if z['stage']=='free'and z['label']==label];assert len(rows)==32
   g=collections.defaultdict(list);m=collections.defaultdict(lambda:dict(n=0,exact=0,available=0))
   for z in rows:
    r=z['row'];assert r['full_rank'][0]['full_vocabulary_count']==50257
    g[r['pair']].append(z);d=m[z['row']['pair'].rsplit('-',2)[0]];d['n']+=1;d['exact']+=bool(r['exact_eos']);d['available']+=bool(r['full_rank'][0]['eventful'])
   pairs=[]
   for k,rr in g.items():
    assert len(rr)==2
    l,h=sorted(rr,key=lambda z:z['ctx']);assert l['row']['target']!=h['row']['target']
    ml,mh=l['mods'],h['mods']
    if ml and mh:assert ml[0]['input_ids']==mh[0]['input_ids'] and ml[0]['source_identity']==mh[0]['source_identity']
    if k.startswith('train'):assert ml and mh and ml[0]['identity_supported'] and mh[0]['identity_supported']
    pairs.append({'pair':k,'both_exact':l['row']['exact_eos']and h['row']['exact_eos'],'levels':[ml[0]['ach']if ml else None,mh[0]['ach']if mh else None],
                  'beta':[ml[0]['beta']if ml else None,mh[0]['beta']if mh else None],'same_raw':l['preps'][0]['raw_sha']==h['preps'][0]['raw_sha'],
                  'same_chosen':l['preps'][0]['chosen_sha']==h['preps'][0]['chosen_sha'],'same_poles':l['preps'][0]['poles']==h['preps'][0]['poles'],
                  'same_decisions':l['row']['decision_ids']==h['row']['decision_ids'],'identity_supported':[bool(ml and ml[0]['identity_supported']),bool(mh and mh[0]['identity_supported'])],'source_identity':ml[0]['source_identity']if ml else None})
   panels[label]={'metrics':m,'pairs':pairs}
  cases={z['key']:z for z in n[0]['cases']};exposures=collections.Counter(k.startswith('alt-train-view-')for z in t for k in z['schedule']);assert sum(exposures.values())==96 and exposures[True]==(48 if arm=='dual'else 0);assert all(cases[k]['split']=='train'for z in t for k in z['schedule']);
  a[tag]={'start':n[0],'target_schedule':[[cases[k]['target']for k in z['schedule']]for z in t],'view_exposures':dict(exposures),'schedule':[z['schedule']for z in t],'free':sum(z['stage']=='free'for z in n),'eval_ticks':sum(z['row']['physical_ticks']for z in n if z['stage']=='free'),'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'panels':panels,'guard':(W/f'{tag}-guard.log').read_text()}
for s in tuple(map(int,sys.argv[2:])) or (2381,2383):
 b=a[f'{s}-single'];d=a[f'{s}-dual'];assert b['start']['source_fit']==d['start']['source_fit'] and b['start']['cases']==d['start']['cases'] and b['start']['owner']==d['start']['owner'] and b['target_schedule']==d['target_schedule']
 r1=[z for z in map(json.loads,open(W/f'{s}-single-main.jsonl'))if z['stage']=='free'and z['label']=='initial'];r2=[z for z in map(json.loads,open(W/f'{s}-dual-main.jsonl'))if z['stage']=='free'and z['label']=='initial'];assert len(r1)==len(r2)==32 and all(x['case']==y['case']and x['row']==y['row']for x,y in zip(r1,r2))
print(json.dumps(a,indent=2,allow_nan=False))
