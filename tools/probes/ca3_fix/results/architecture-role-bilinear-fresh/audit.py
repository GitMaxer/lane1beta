import json,sys,collections,math
from pathlib import Path
W=Path(sys.argv[1])
def read(p):return [json.loads(l)for l in p.open()]
def cosine(a,b):
 d=sum(x*y for x,y in zip(a,b));n=(sum(x*x for x in a)*sum(y*y for y in b))**.5
 return d/n if n else None
def group(n):
 pending=collections.defaultdict(list);valid={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n'] and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr
 return valid
def metrics(rows):
 out={}
 for r in rows:
  key=(r['split'],r['contrast'],r['pair'].split('-')[1])
  g=out.setdefault('/'.join(key),{'n':0,'exact':0,'available':0})
  g['n']+=1;g['exact']+=bool(r['exact_eos']);g['available']+=bool(r['full_rank'][0]['eventful'])
 return out
def one(tag):
 n=read(W/(tag+'-main.jsonl'));credit=read(W/(tag+'-credit.jsonl'))
 v=group(n);assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 tr=[x for x in n if x['stage']=='train']
 for t in tr:
  assert t['ticks']==240 and len(t['actual_schedule'])==24
  w=[x for x in credit if x['stage']=='learn' and x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==48
  assert all(x['target']==y['target'] and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 summaries={}
 for label,rows in v.items():
  lookup={(r['pair'].split('-')[1],r['contrast'],r['assignment'],r['role']):r for r in rows}
  assert len(lookup)==48
  pairs=[]
  for obj,form,ass,role in lookup:
   if form!='active':continue
   a=lookup[(obj,'active',ass,role)];para=lookup[(obj,'passive',ass,role)];rev=lookup[(obj,'active',1-ass,role)];flip=lookup[(obj,'active',ass,1-role)]
   assert a['target']==para['target'] and a['target']!=rev['target']and a['target']!=flip['target']
   def compare(b):
    pa,pb=a['prep'][0],b['prep'][0]
    da,db=a['distributions'][0],b['distributions'][0]
    sa=[(x['sdr']['sha'],len(x['sdr']['active']))for x in a['cleanup']];sb=[(x['sdr']['sha'],len(x['sdr']['active']))for x in b['cleanup']]
    return {'source_sdr_equal':bool(sa)and sa==sb,'source_active_a':[n for _,n in sa],'source_active_b':[n for _,n in sb],'transport_equal':pa['calibrated_transport_ids']==pb['calibrated_transport_ids'],'same_chosen_sha':pa['chosen']['sha']==pb['chosen']['sha'],'same_read_sha':da['read']['sha']==db['read']['sha'],'same_tokens':a['decision_ids']==b['decision_ids'],'same_clock':a['physical_ticks']==b['physical_ticks'],'same_source_ids':[z['source_ids']for z in a['cleanup']]==[z['source_ids']for z in b['cleanup']],'case':b['case_id'],'raw_cos':cosine(pa['raw']['values'],pb['raw']['values']),'chosen_cos':cosine(pa['chosen']['values'],pb['chosen']['values']),'same_poles':pa['selected_ids']==pb['selected_ids'],'same_trajectory':pa['trajectory']==pb['trajectory'],'read_cos':cosine(da['read']['values'],db['read']['values'])if da['eventful']and db['eventful']else None,'both_eventful':da['eventful']and db['eventful'],'both_exact':a['exact_eos']and b['exact_eos']}
   pairs.append({'case':a['case_id'],'group':obj.split('_')[1],'object':obj.split('_')[0],'paraphrase':compare(para),'reversal':compare(rev),'role_flip':compare(flip)})
  summaries[label]={'binding_supported':sum(bool(x['prep'][0]['binding']['supported'])for x in rows),'binding_q':[x['prep'][0]['binding'].get('q')for x in rows],'metrics':metrics(rows),'pairs':pairs,'relevant_bindings':sum(bool(x['prep'][0]['bindings'])for x in rows),'rows':[{k:x[k]for k in ('case_id','decision_ids','exact_eos','physical_ticks')}for x in rows]}
 source={stage:{'total':sum(z['stage']==stage for z in credit),'unqualified':sum(z['stage']==stage and not z['qualified']for z in credit)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(W/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'source':source,'panels':summaries,'summary':n[-1]if n[-1]['stage']=='summary'else None,'start':n[0],'schedule':[t['actual_schedule']for t in tr]}
a={f'{s}-{m}':one(f'{s}-{m}')for s in (2153,2161)for m in ('neutral','intact','reverse')}
for s in (2153,2161):
 x,y=a[f'{s}-neutral'],a[f'{s}-intact']
 assert x['start']['phase_receipt']==y['start']['phase_receipt'] and x['start']['cases']==y['start']['cases'] and x['start']['owner']==y['start']['owner'] and x['schedule']==y['schedule']
 assert x['start']['phase_receipt']==a[f'{s}-reverse']['start']['phase_receipt'] and x['start']['cases']==a[f'{s}-reverse']['start']['cases'] and x['start']['owner']==a[f'{s}-reverse']['start']['owner'] and x['schedule']==a[f'{s}-reverse']['schedule']
 a1,b1=(read(W/f'{s}-{mode}-main.jsonl')for mode in ('neutral','intact'))
 aa,bb=([z for z in n if z['stage']=='train']for n in (a1,b1))
 y['train_cross']=[{'wave':r['wave'],'W_exact':r['after']['W']==q['after']['W'],'bank_exact':r['after']['bank']==q['after']['bank']}for r,q in zip(aa,bb)]
print(json.dumps(a,indent=2,allow_nan=False))
