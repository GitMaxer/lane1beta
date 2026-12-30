"""Independent C1 receipt audit: chronology, source group, writer join, full-vocab rank."""
import argparse,base64,gzip,hashlib,json,math,collections
from pathlib import Path
import numpy as np
from source_panel import parse
def req(v,m):
 if not v:raise RuntimeError(m)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:
  for l in f:
   try:yield json.loads(l)
   except json.JSONDecodeError:break
def sha(x):return hashlib.sha256(x).hexdigest()
def one(path):
 raw=list(read(path));start=raw[0];req(start['stage']=='start'and start['seed']==3413,'exact cohort')
 case={z['key']:z for z in start['cases']};out={};term=raw[-1]
 for sens,mode in start['arms']:
  arm=sens+'_'+mode;rows=[x for x in raw if x.get('arm')==arm];rest=next((x for x in rows if x['stage']=='arm_restored'),None);t=next((x for x in rows if x['stage']=='arm_terminal'),None)
  if not rows:continue
  if not rest or not t:out[arm]=dict(status='PARTIAL',stages=collections.Counter(x['stage']for x in rows));continue
  req(rest['owner']==start['owner']and rest['clock']==0,'exact owner restore')
  train=[x for x in rows if x['stage']=='training'];live=[x for x in rows if x['stage']=='live_W'];wr=[x for x in rows if x['stage']=='writer']
  req(len(train)==3 and len(live)==len(wr)==192 and sum(x['physical_ticks']for x in train)==960,'actual train inventory')
  committed={};qualified=0
  for x,y in zip(live,wr):
   z=y['receipt'];req(x['lesson_id']==z['lesson_id']and x['position']==z['position'] and x['target']==z['target'] and x['scored']==z['scored'] and x['w_before']==z['w_before'] and x['w_after']==z['w_after'] and abs(x['applied_native_norm']-z['w_applied'])<=1e-6,'actual local writer join')
   if not x['scored']:continue
   req(abs(x['update_read_norm']-x['read_norm'])<=2e-6*max(x['read_norm'],1),'actual read norm')
   h=x['history']
   if x['role']!='ONSET':
    req(h['status']=='other_phase'and x['candidate_sha']==x['actual_input_sha'],'unchanged genuine STOP/continuation')
    continue
   key=x['lesson_id'].split('-',2)[2];c=case[key];b=c['prompt'].encode('utf-8');f=parse(b);req(c['split']=='train'and f is not None and h['source']==key and h['source_raw_sha']==sha(b),'source-only train witness')
   g=sha(b[:f.question.start]+b'|'+(b'badge' if b'badge color'in f.question.resolve(b)else b'identity'))
   req(g==h['body_group'] and h['query_marker']==f.query_marker.resolve(b).hex(),'literal clause/query marker')
   if h['status']=='qualified':
    qualified+=1;p=committed[h['prior_event']]
    req(p['body_group']==h['body_group']and p['query_marker']!=h['query_marker']and p['source']!=h['source']and p['source_raw_sha']==h['prior_raw_sha']and p['source_raw_sha']!=h['source_raw_sha']and p['input']==h['prior_sha']and p['tick']==h['prior_tick']and p['tick']<h['tick'],'prior actual read/source continuity')
    req(h['angle']==(.125 if mode!='stock'else 0.),'fixed angle policy')
   else:req(x['actual_input_sha']==x['candidate_sha']and h['angle']==0.,'no unsupported update rotation')
   if mode=='stock':req(x['actual_input_sha']==x['candidate_sha'],'stock writer exact')
   req(x['lesson_id']not in committed,'unique onset')
   committed[x['lesson_id']]=dict(h,input=x['actual_input_sha'])
  panels=[x for x in rows if x['stage']=='panel'];req(collections.Counter(z['tag']for z in panels)=={'pre-A':24,'post-A':24,'negative':3},'complete full free panels')
  post={};counts=collections.Counter()
  for z in panels:
   want=z['expected'];rr=z['ranks'];res=z['actual']
   for r0,receipt in zip(rr,z['receipts']):
    b=base64.b64decode(r0['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and sha(b)==r0['score_f32_sha256'],'actual full-vocab score bytes')
    if r0['eventful']:req(int(v.argmax())==r0['winner']==receipt['argmax'],'actual native rank')
   if want is not None:req(z['exact']==(res['decision_ids']==want and res['learned_eos'] and res['eventless_decisions']==0 and res['observed_output'].strip()==case[z['key']]['response']),'native exact content+EOS')
   if z['tag']=='post-A':post[z['key']]=z
   if z['tag']=='negative':
    begins=[e for e in z['geometry']if e['stage']=='hmce_begin'];req(len(begins)==1 and not begins[0]['grammar_parsed'],'false source authority')
  paired={}
  for split in ('train','heldout'):
   pairs=collections.defaultdict(list)
   for key,z in post.items():
    if z['split']!=split:continue
    again=key.split('-');pairs[tuple(again[:4]+again[5:])].append(z)
   req(all(len(v)==2 for v in pairs.values()),'paired role inventory')
   paired[split]=dict(pairs=len(pairs),both_exact=sum(all(z['exact'] for z in v)for v in pairs.values()),both_first_correct=sum(all(z['ranks'][0]['eventful']and z['ranks'][0]['winner']==z['expected'][0]for z in v)for v in pairs.values()))
  out[arm]=dict(status='COMPLETE',terminal=t,paired=paired,qualified_ONSET=qualified,actual_W_dose=sum(x['applied_native_norm']for x in live),scored=sum(x['scored']for x in live),lessons=96,train_ticks=960,free=len(panels),free_ticks=sum(z['actual']['physical_ticks']for z in panels),prior_read_vector_bytes_not_archived=True)
 return dict(status=term.get('status','PARTIAL')if term['stage']=='terminal'else'PARTIAL',arms=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(one(a.path),indent=2,allow_nan=False))
