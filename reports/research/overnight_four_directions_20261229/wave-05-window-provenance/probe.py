import argparse,copy,hashlib,json,random,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.scalable_corpus import records
from training.scalable.scalable_learning import episodes
from tools.scalable_live import windows
from byte_window import raw,cue,occurrence,certify,digest
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
ANS=('猫狗鸟','こんにちは世界','안녕 세계','สวัสดีโลก','हिन्दी नमस्ते','বাংলা ভাষা','مرحبا بالعالم','שלום עולם','🧑‍🔬🟢','café naïve','Привет мир','hello world','x�y')
IO=SimpleNamespace(records=records,episodes=episodes)
def thash(t):return digest(t.detach().cpu().contiguous().numpy().tobytes())
def core(a,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False,integration_config=IntegrationConfig(language_full_window=True))
 return c
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
 assert len(set(x))==1
 return x[0]
def write_fixture(p):
 rows=[dict(prompt=f'Archive item {i}',answer=s,group='g1') for i,s in enumerate(ANS)]
 rows.append(dict(rows[0]))
 p.write_bytes(b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in rows))
 return rows
def audit(a,c,file):
 doc=file.read_bytes();sha=digest(doc);rowraw={};n=0
 for line in doc.splitlines(keepends=True):n+=len(line);rowraw[n]=line
 out=[]
 for chunk in (1,2,3,4,8):
  ws=list(windows(IO,c,file,chunk,0,0));by={}
  for w in ws:
   row=w.row;p=w.pair;ids=c.encode_text(row.answer);offset=w.offset
   stock_text=row.prompt+('\n'+c.decode_tokens(ids[max(0,offset-chunk):offset]) if offset else '')
   assert p.stimulus_ids==c.encode_text(stock_text)
   fixed_text,receipt=cue(row.prompt,c._id_to_token_raw,ids[:offset],chunk)
   # No future tokens can enter safe_past; target reconstruction independent.
   stock_ctx=stock_text[len(row.prompt)+1:] if offset else ''
   previous=raw(c._id_to_token_raw,ids[max(0,offset-chunk):offset])
   try:previous.decode('utf-8','strict');valid=True
   except UnicodeDecodeError:valid=False
   assert bytes.fromhex(receipt['safe_hex']).decode('utf-8','strict')==fixed_text[len(row.prompt)+1:] if fixed_text!=row.prompt else receipt['visible_start']==receipt['visible_end']
   fixed_ids=c.encode_text(fixed_text)
   by.setdefault(row.cursor,[]).extend(p.response_ids+([c.eos_token_id] if p.is_final else []))
   out.append(dict(chunk=chunk,row_cursor=row.cursor,prompt=row.prompt,answer=row.answer,offset=offset,content=p.response_ids,final=p.is_final,event=p.event_address,occurrence=occurrence(sha,row.cursor,rowraw[row.cursor],offset),stock_text=stock_text,fixed_text=fixed_text,stock_ids=p.stimulus_ids,fixed_ids=fixed_ids,stock_invalid=not valid,stock_replacement=stock_ctx.count('\ufffd'),fixed_replacement=fixed_text[len(row.prompt):].count('\ufffd'),receipt=receipt))
  for row in records(file,split='train'):assert by[row.cursor]==c.encode_text(row.answer)+[c.eos_token_id]
 return out
def train(a,seed,arm,windows0):
 c=core(a,seed);c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw));h=c.life.hippo.episodic;rows=[];start=clock(c);sll=int(c.spiking_language_loop.total_updates)
 original_prepare=c._prepare_language_query;original_token=c._language_token_components;original_credit=c.life.record_credit;original_store=h.store_episode
 for w in windows0:
  p=copy.deepcopy(w.pair);offset=w.offset
  if arm=='safe':
   ids=c.encode_text(w.row.answer);txt,_=cue(w.row.prompt,c._id_to_token_raw,ids[:offset],a.chunk)
   p.stimulus_ids=c.encode_text(txt)
  item=dict(event=p.event_address,stimulus_ids=p.stimulus_ids,targets=p.response_ids+([c.eos_token_id] if p.is_final else []),query=None,credits=[],stores=[])
  token_state={}
  def prep(*args,**kwargs):
   before=clock(c);r=original_prepare(*args,**kwargs);after=clock(c)
   st=c.life._last_hippo.hippo
   item['query']=dict(before=before,after=after,hashes=[thash(getattr(st,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)],input_sha=thash(args[1]),resolved_sha=thash(r[0]))
   return r
  def tok(*args,**kwargs):
   before=clock(c);out=original_token(*args,**kwargs);after=clock(c);co=out[1]
   token_state.update(before=before,after=after,frames=[int(f.tick_id) for f in co.zone_event_frames],physical_input_sha=thash(co.presented_input),terminal_hashes=[thash(getattr(c.life._last_hippo.hippo,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)])
   return out
  def credit(*args,**kwargs):
   receipt=copy.deepcopy(kwargs['learning_receipt']);item['credits'].append(dict(**token_state,receipt=receipt))
   return original_credit(*args,**kwargs)
  def store(ec,dg,ca3,*args,**kwargs):
   p0=kwargs.get('language_payload');ctx=kwargs.get('context')
   st=dict(tick=clock(c),onset_hashes=[thash(x) for x in (ec,dg,ca3,ctx)],receipt=copy.deepcopy(p0['learning_receipt']),chronology=kwargs.get('chronology'),before=len(h.episodes),key_sha=digest(p0['key'].encode()))
   accepted=original_store(ec,dg,ca3,*args,**kwargs)
   st.update(accepted=bool(accepted),after=len(h.episodes))
   if accepted:
    ep=h.episodes[-1];payload=ep[5];eid=payload['dht_episode_id']
    st.update(eid=eid,stored_receipt=payload['learning_receipt'],stored_hashes=[thash(x) for x in (*ep[:3],payload['query_context'])],native_address_verified=h.check_language_owner_addresses([(len(h.episodes)-1,ep,eid)])[len(h.episodes)-1],has_chronology=len(ep)>6)
   item['stores'].append(st);return accepted
  c._prepare_language_query=prep;c._language_token_components=tok;c.life.record_credit=credit;h.store_episode=store
  before=clock(c)
  try:
   result=c.train_wave_with_neuromodulator_reward([p],wave_idx=len(rows)+1,training_modules='hippocampus',query_preparation_mode=getattr(a,'mode','native'))
  finally:
   c._prepare_language_query=original_prepare;c._language_token_components=original_token;c.life.record_credit=original_credit;h.store_episode=original_store
  item.update(before=before,after=clock(c),blocked=result['physiology_blocked_pairs'],report_receipts=result['pair_training_statuses'][0]['token_credit_receipts'])
  item['certified']=certify(item,item['targets'])
  rows.append(item)
  print(seed,arm,len(rows),'clock',clock(c),'store',[(x['accepted'],x['tick']) for x in item['stores']],'cert',item['certified'],flush=True)
 assert c.spiking_language_loop.total_updates==sll
 return dict(seed=seed,arm=arm,mode=getattr(a,'mode','native'),physical_ticks=clock(c)-start,rows=rows,sll_updates=0)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 write_fixture(a.fixture);c=core(a,79)
 checks=audit(a,c,a.fixture)
 small=[w for w in windows(IO,c,a.fixture,a.chunk,0,0) if w.row.answer in (ANS[0],ANS[8],ANS[11])]
 print('audit',len(checks),'windows',len(small),flush=True)
 res=[train(a,seed,arm,small) for seed in (79,80) for arm in ('stock','safe')]
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,checks=checks,runs=res,physical_ticks=sum(x['physical_ticks'] for x in res)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(checks),sum(x['physical_ticks'] for x in res))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk',type=int,default=2);run(p.parse_args())
