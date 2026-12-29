import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);out={}
for seed in (2237,2239):
 for arm in ('neutral','color'):
  tag=f'{seed}-{arm}';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];assert n[-1]['status']=='complete'
  gate=next(z for z in n if z['stage']=='historical_gate');assert gate['exact']==gate['n']==64
  base=[z for z in n if z['stage']=='free'and z['label']=='after_training'];assert len(base)==32
  def metrics(rows):
   groups=collections.defaultdict(list);p=collections.defaultdict(list)
   for z in rows:groups[z['row']['pair'].rsplit('-',2)[0]].append(z);p[z['row']['pair']].append(z)
   return {g:{'exact':sum(z['row']['exact_eos']for z in rr),'available':sum(z['row']['full_rank'][0]['eventful']for z in rr),'both':sum(len(v)==2 and all(r['row']['exact_eos']for r in v)for k,v in p.items()if k.rsplit('-',2)[0]==g)}for g,rr in groups.items()}
  alt={}
  for mode in ('quiet2','ado75','theta2'):
   r=[z for z in n if z['stage']=='retry'and z['mode']==mode];chosen={z['case']:z for z in r};hybrid=[chosen.get(z['case'],z)for z in base]
   alt[mode]={'retries':len(r),'available':sum(z['row']['full_rank'][0]['eventful']for z in r),'exact':sum(z['row']['exact_eos']for z in r),'hybrid':metrics(hybrid)}
  assert all(z['exact'] for z in n if z['stage'] in ('state_restore','retry_restore'))
  tr=[z for z in n if z['stage']=='train'];allfree=[z for z in n if z['stage'] in ('free','retry')]
  out[tag]={'status':n[-1]['status'],'free':len(allfree),'eval_ticks':sum(z['row']['physical_ticks']for z in allfree),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'base':metrics(base),'scope':[z for z in n if z['stage']=='retry_scope'],'arms':alt,'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
