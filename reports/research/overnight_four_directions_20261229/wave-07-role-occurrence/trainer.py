"""Actual full-vocab native scalable window trainer, with source-only role receipt."""
import argparse,copy,json,subprocess,time,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.scalable_corpus import records
from training.scalable.scalable_learning import episodes
from tools.scalable_live import windows
from occurrence import analyze,verify,digest
from probe import clock,thash,PIN,ASSETS
from fixtures import MAP,CASES,TRAIN_IDX
from byte_window import certify,occurrence
IO=SimpleNamespace(records=records,episodes=episodes)
def core(a,seed,order):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False,integration_config=IntegrationConfig(language_full_window=True))
 c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw))
 for role,filler in MAP if order=='forward' else reversed(MAP):assert c.role_filler_binder.register_emergent_stdp_bindings({role:(filler,.9)})==1
 return c
def fixture(path):
 rows=[dict(prompt=CASES[i][1],answer='ready',group='g1') for i in TRAIN_IDX]
 rows.append(dict(rows[1]))
 blob=b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in rows)
 path.write_bytes(blob);cursor=0;out={}
 for row in blob.splitlines(keepends=True):cursor+=len(row);out[cursor]=row
 return digest(blob),out
def train(a,seed,order,arm,mode,corpus_sha,line_bytes):
 c=core(a,seed,order);h=c.life.hippo.episodic;b=c.role_filler_binder;sll=int(c.spiking_language_loop.total_updates)
 original_prepare=c._prepare_language_query;original_token=c._language_token_components;original_credit=c.life.record_credit;original_store=h.store_episode;original_rewrite=b.rewrite_utterance_to_canonical_for_ca3
 ws=list(windows(IO,c,a.fixture,8,0,0));rows=[];assert len(ws)==len(TRAIN_IDX)+1
 map0=dict(b.dynamic_stdp_role_map)
 for w in ws:
  p=copy.deepcopy(w.pair)
  item=dict(event=p.event_address,stimulus_ids=p.stimulus_ids,targets=p.response_ids+([c.eos_token_id] if p.is_final else []),query=None,credits=[],stores=[],occurrence=occurrence(corpus_sha,w.row.cursor,line_bytes[w.row.cursor],w.offset),prompt=w.row.prompt)
  token_state={};canon=[]
  def prep(*args,**kwargs):
   txt=args[0];ids=c.encode_text(txt)
   assert ids==p.stimulus_ids and txt==w.row.prompt
   r0=analyze(b,txt,ids,c._id_to_token_raw);assert verify(r0,b,txt,ids,c._id_to_token_raw)
   item['role_receipt']=r0
   item['stock_bindings']=b.extract_slot_bindings(txt)
   canon.clear() # Exclude two detached receipt verification rewrites; capture actual query only.
   # Stock path unmodified; candidate passes only certified native-compatible map.
   if arm=='guard':kwargs['role_filler_bindings']=r0['bindings']
   before=clock(c);r=original_prepare(*args,**kwargs);after=clock(c)
   st=c.life._last_hippo.hippo
   item['query']=dict(before=before,after=after,hashes=[thash(getattr(st,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)],input_sha=thash(args[1]),resolved_sha=thash(c._decoder_query(r[0],r[1])),canonical=canon[-1] if canon else None)
   assert len(canon)==1, dict(canon=canon, kwargs=kwargs, use_ngrams=c.use_ngrams)
   return r
  def rewrite(txt,bind):
   ans=original_rewrite(txt,bind);canon.append(dict(text=txt,bindings=bind,result=ans));return ans
  def tok(*args,**kwargs):
   before=clock(c);out=original_token(*args,**kwargs);after=clock(c);co=out[1]
   token_state.update(before=before,after=after,frames=[int(f.tick_id) for f in co.zone_event_frames],physical_input_sha=thash(co.presented_input),terminal_hashes=[thash(getattr(c.life._last_hippo.hippo,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)])
   return out
  def credit(*args,**kwargs):
   item['credits'].append(dict(**token_state,receipt=copy.deepcopy(kwargs['learning_receipt'])));return original_credit(*args,**kwargs)
  def store(ec,dg,ca3,*args,**kwargs):
   p0=kwargs.get('language_payload');ctx=kwargs.get('context')
   st=dict(tick=clock(c),onset_hashes=[thash(x) for x in (ec,dg,ca3,ctx)],receipt=copy.deepcopy(p0['learning_receipt']),chronology=kwargs.get('chronology'),before=len(h.episodes),key_sha=digest(p0['key'].encode()))
   accepted=original_store(ec,dg,ca3,*args,**kwargs)
   st.update(accepted=bool(accepted),after=len(h.episodes))
   if accepted:
    ep=h.episodes[-1];payload=ep[5];eid=payload['dht_episode_id']
    st.update(eid=eid,stored_receipt=payload['learning_receipt'],stored_hashes=[thash(x) for x in (*ep[:3],payload['query_context'])],native_address_verified=h.check_language_owner_addresses([(len(h.episodes)-1,ep,eid)])[len(h.episodes)-1],has_chronology=len(ep)>6)
   item['stores'].append(st);return accepted
  c._prepare_language_query=prep;c._language_token_components=tok;c.life.record_credit=credit;h.store_episode=store;b.rewrite_utterance_to_canonical_for_ca3=rewrite
  before=clock(c)
  try:result=c.train_wave_with_neuromodulator_reward([p],wave_idx=len(rows)+1,training_modules='hippocampus',query_preparation_mode=mode)
  finally:c._prepare_language_query=original_prepare;c._language_token_components=original_token;c.life.record_credit=original_credit;h.store_episode=original_store;b.rewrite_utterance_to_canonical_for_ca3=original_rewrite
  item.update(before=before,after=clock(c),blocked=result['physiology_blocked_pairs'],report_receipts=result['pair_training_statuses'][0]['token_credit_receipts'])
  item['certified']=certify(item,item['targets'])
  assert item['certified'] and map0==b.dynamic_stdp_role_map
  rows.append(item)
  print(seed,order,arm,mode,len(rows),clock(c),[(s['accepted'],s['tick']) for s in item['stores']],flush=True)
 assert int(c.spiking_language_loop.total_updates)==sll
 return dict(seed=seed,order=order,arm=arm,mode=mode,rows=rows,physical_ticks=clock(c),sll_updates=0)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);sha,lines=fixture(a.fixture);runs=[]
 for seed in a.seeds:
  for order in ('forward','reverse'):
   for arm in ('stock','guard'):
    for mode in ('native','consistent'):runs.append(train(a,seed,order,arm,mode,sha,lines))
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,corpus_sha=sha,runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,allow_nan=False,separators=(',',':'),ensure_ascii=False);f.write('\n')
 print('done',len(runs),sum(r['physical_ticks'] for r in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[93,94]);run(p.parse_args())
