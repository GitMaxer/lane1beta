import argparse,copy,json,subprocess,random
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
from ziwago.cognition.language import query_preparation as qp
from layout import digest,view,raw,exact
from probe import clock,thash,PIN,ASSETS,structural_hook
from byte_window import certify,occurrence
from fixtures import PAIRS,PLAIN
IO=SimpleNamespace(records=records,episodes=episodes)
TRAIN=(0,2,5,6,8,9,13,16)
def core(a,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False,integration_config=IntegrationConfig(language_full_window=True))
 c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw));return c
def fixture(path,answers=False):
 rows=[]
 if answers:
  for i,t in enumerate(('blue',' blue','blue ','blue\n','\tblue','結果','結果\u00a0','結果\n')):
   rows.append(dict(prompt='archive literal field',answer=t,group='g1'))
 else:
  for i in TRAIN:
   name,l,r=PAIRS[i];rows.extend([dict(prompt=l,answer='ready',group='g1'),dict(prompt=r,answer='ready',group='g1')])
  rows.extend([dict(prompt=t,answer='ready',group='g1') for t in PLAIN[0][1:]])
 blob=b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in rows);path.write_bytes(blob);cursor=0;out={}
 for row in blob.splitlines(keepends=True):cursor+=len(row);out[cursor]=row
 return digest(blob),out
def train(a,seed,arm,corpus_sha,line_bytes,answers=False):
 c=core(a,seed);h=c.life.hippo.episodic;sll=int(c.spiking_language_loop.total_updates)
 original_prepare=c._prepare_language_query;original_token=c._language_token_components;original_credit=c.life.record_credit;original_store=h.store_episode;original_order=qp.prepare_ordered_residual_input
 ws=list(windows(IO,c,a.fixture,32,0,0));rows=[];assert len(ws)==(8 if answers else 18)
 for wi,w in enumerate(ws):
  p=copy.deepcopy(w.pair);rawrow=json.loads(line_bytes[w.row.cursor]);literal_prompt=rawrow['prompt'];literal_answer=rawrow['answer'];source=view(c,literal_prompt);plain=not answers and wi>=16
  assert p.is_final and w.offset==0 and raw(c._id_to_token_raw,p.stimulus_ids)==(' '+literal_prompt.strip()).encode('utf-8')
  stock_ids=list(p.stimulus_ids);stock_targets=list(p.response_ids)+[c.eos_token_id]
  if answers and arm=='literal_target':
   p.response_ids=exact(' '+literal_answer);assert raw(c._id_to_token_raw,p.response_ids)==b' '+literal_answer.encode('utf-8')
  if not answers and not plain and arm in ('literal_stim','layout_stim'):p.stimulus_ids=list(source['ids'])
  targets=p.response_ids+[c.eos_token_id]
  if not answers:assert targets==stock_targets
  item=dict(event=p.event_address,stimulus_ids=p.stimulus_ids,stock_ids=stock_ids,targets=targets,stock_targets=stock_targets,source=source,answer_hex=literal_answer.encode().hex(),answer_observed_hex=raw(c._id_to_token_raw,p.response_ids).hex(),plain=plain,query=None,credits=[],stores=[],occurrence=occurrence(corpus_sha,w.row.cursor,line_bytes[w.row.cursor],w.offset),before=clock(c))
  policy='stock' if answers or plain or arm=='stock' else 'layout' if arm=='layout_stim' else 'exact'
  hook,receipt,notes=structural_hook(c,literal_prompt,policy,original_order);assert receipt==source
  token_state={}
  def prep(*args,**kwargs):
   before=clock(c);out=original_prepare(*args,**kwargs);after=clock(c);st=c.life._last_hippo.hippo
   item['query']=dict(before=before,after=after,hashes=[thash(x) for x in (st.ec,st.dg,st.ca3,h._context_ema)],input_sha=thash(args[1]),resolved_sha=thash(c._decoder_query(out[0],out[1])),schema_prompt=args[0],poles=[thash(v) for v in out[1]])
   assert args[0]==literal_prompt.strip()
   return out
  def tok(*args,**kwargs):
   before=clock(c);out=original_token(*args,**kwargs);after=clock(c);co=out[1]
   token_state.update(before=before,after=after,frames=[int(f.tick_id) for f in co.zone_event_frames],physical_input_sha=thash(co.presented_input),terminal_hashes=[thash(getattr(c.life._last_hippo.hippo,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)])
   return out
  def credit(*args,**kwargs):
   item['credits'].append(dict(**token_state,receipt=copy.deepcopy(kwargs['learning_receipt'])));return original_credit(*args,**kwargs)
  def store(ec,dg,ca3,*args,**kwargs):
   p0=kwargs.get('language_payload');ctx=kwargs.get('context')
   st=dict(tick=clock(c),onset_hashes=[thash(x) for x in (ec,dg,ca3,ctx)],receipt=copy.deepcopy(p0['learning_receipt']),chronology=kwargs.get('chronology'),before=len(h.episodes),key_sha=digest(p0['key'].encode()))
   assert p0['target_ids']==targets and p0['key']==':'.join(map(str,(*p.stimulus_ids,-1,*targets)))
   accepted=original_store(ec,dg,ca3,*args,**kwargs);st.update(accepted=bool(accepted),after=len(h.episodes))
   if accepted:
    ep=h.episodes[-1];payload=ep[5];eid=payload['dht_episode_id']
    st.update(eid=eid,stored_receipt=payload['learning_receipt'],stored_hashes=[thash(x) for x in (*ep[:3],payload['query_context'])],native_address_verified=h.check_language_owner_addresses([(len(h.episodes)-1,ep,eid)])[len(h.episodes)-1],has_chronology=len(ep)>6)
   item['stores'].append(st);return accepted
  c._prepare_language_query=prep;c._language_token_components=tok;c.life.record_credit=credit;h.store_episode=store;qp.prepare_ordered_residual_input=hook
  try:result=c.train_wave_with_neuromodulator_reward([p],wave_idx=len(rows)+1,training_modules='hippocampus',query_preparation_mode='consistent')
  finally:c._prepare_language_query=original_prepare;c._language_token_components=original_token;c.life.record_credit=original_credit;h.store_episode=original_store;qp.prepare_ordered_residual_input=original_order
  item.update(after=clock(c),blocked=result['physiology_blocked_pairs'],report_receipts=result['pair_training_statuses'][0]['token_credit_receipts'],notes=notes)
  item['certified']=certify(item,targets);assert item['certified']
  if policy!='stock' and len(item['query']['poles'])==1:assert len(notes)==1
  rows.append(item);print(seed,arm,wi,clock(c),item['stores'][0]['accepted'],flush=True)
 assert int(c.spiking_language_loop.total_updates)==sll
 return dict(seed=seed,arm=arm,answers=answers,rows=rows,physical_ticks=clock(c),sll_updates=0)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);sha,lines=fixture(a.fixture,answers=a.answers);runs=[]
 for seed in a.seeds:
  for arm in (('stock','literal_target') if a.answers else ('stock','side_exact','literal_stim','layout_stim')):
   runs.append(train(a,seed,arm,sha,lines,answers=a.answers))
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,corpus_sha=sha,runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,allow_nan=False,ensure_ascii=False,separators=(',',':'));f.write('\n')
 print('done',len(runs),sum(r['physical_ticks'] for r in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[107,108]);p.add_argument('--answers',action='store_true');run(p.parse_args())
