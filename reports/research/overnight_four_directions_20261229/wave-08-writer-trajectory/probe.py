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
from ziwago.memory.hippocampus import _episode_chronology,_chronology_conflicts
from byte_window import certify,occurrence,cue,digest
from ledger import Ledger,before_write,replay_ledger,key
from direct import build_graph,path,replay_revalidated,thash
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
IO=SimpleNamespace(records=records,episodes=episodes)
ROWS=(
 (('Archive route alpha','blue green red gold black white'),('Archive route beta','猫狗鸟'),('Archive route alpha','blue green red gold black white')),
 (('Archive route alpha','pink brown tan gray black white'),('Archive route beta','狗猫鸟'),('Archive route gamma','hello world this is a test')),
)
def core(a,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False,integration_config=IntegrationConfig(language_full_window=True))
 c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw));return c
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)];assert len(set(x))==1;return x[0]
def fixtures(a):
 a.fixture_dir.mkdir(exist_ok=True);paths=[];meta={}
 for i,rs in enumerate(ROWS):
  p=a.fixture_dir/f'source_{i}.jsonl';blob=b''.join((json.dumps(dict(prompt=q,answer=t,group='g1'),ensure_ascii=False)+'\n').encode() for q,t in rs)
  p.write_bytes(blob);sha=digest(blob);cursor=0
  for line in blob.splitlines(keepends=True):cursor+=len(line);meta[(i,cursor)]=(sha,line)
  paths.append(p)
 return paths,meta
def schedule(c,a,paths,kind,seed):
 allw=[(i,w) for i,p in enumerate(paths) for w in windows(IO,c,p,a.chunk,0,0)]
 if kind=='interleaved':allw.sort(key=lambda x:(x[1].offset,x[0],x[1].row.cursor))
 if kind=='shuffled':
  # Deliberately omit one middle occurrence of the first source record.
  first=allw[0];allw=[x for x in allw if not (x[0]==first[0] and x[1].row.cursor==first[1].row.cursor and x[1].offset==a.chunk)]
  random.Random(seed).shuffle(allw)
 # Retry explicit occurrence in the same execution pass, not a new source row.
 allw.append(allw[0])
 return allw
def native_side(c,run,rows,witness):
 h=c.life.hippo.episodic;d=h.vsa_dht
 graph=build_graph(h,witness);eligible=set(graph['owners'])
 # Independent schedule oracle: reproduce contiguous segments directly from
 # recorded source offsets and observed terminal/query clocks, not chronology fields.
 prev={};seen=set();truth={};resident={ep[5].get('dht_episode_id'):i for i,ep in enumerate(h.episodes) if len(ep)>5 and isinstance(ep[5],dict)}
 for r in rows:
  k=key(r['occurrence']);offset=r['occurrence']['window_offset'];u=(*k,offset);s=r['stores'][0]
  if u in seen:prev.pop(k,None);continue
  seen.add(u);old=prev.get(k)
  if old is not None and not old['final'] and old['occurrence']['window_offset']+old['content_len']==offset and old['stores'][0]['tick']<=r['query']['before']:
   x,y=old['stores'][0].get('eid'),s.get('eid')
   if x in eligible and y in eligible:truth[x]=y
  prev[k]=r
 assert graph['next']==truth, (graph['next'],truth)
 assert not _chronology_conflicts([_episode_chronology(e) for e in h.episodes])
 # All actually live/owned and attested observations, independently of graph.
 expected={eid for eid in witness if eid in d.episodes_vsa and eid in resident}
 assert eligible==expected
 # All directions, native actual bound/unbound counters, no bypass of owner check.
 paths=[];gamma=fillers=correct=0
 for eid in sorted(eligible):
  for direction in ('forward','reverse'):
   via=path(graph,eid,direction,limit=4);oracle=[eid];edges=truth if direction=='forward' else {v:k for k,v in truth.items()}
   while len(oracle)<4 and oracle[-1] in edges:oracle.append(edges[oracle[-1]])
   assert via==oracle
   receipt=replay_revalidated(h,via,direction,witness,limit=4)
   gamma+=receipt['gamma_steps'];fillers+=receipt['fillers'];correct+=receipt['correct']
   paths.append(dict(seed=eid,direction=direction,ids=via))
 # Baseline eligible transitions between adjacent resident list entries,
 # strict SWR native gate also may accept a resident whose DHT link was lost.
 resident_edges=[]
 for i,ep in enumerate(h.episodes[:-1]):
  a=ep[5].get('dht_episode_id') if len(ep)>5 and isinstance(ep[5],dict) else None
  ep2=h.episodes[i+1];b=ep2[5].get('dht_episode_id') if len(ep2)>5 and isinstance(ep2[5],dict) else None
  if a in truth and truth[a]==b:resident_edges.append([a,b])
 # Explicit native SWR over detached real trainer-owned selected sequences:
 # no full sleep / cortical writer. Compare forward and reverse weights.
 swrs=[]
 for a,b in list(truth.items())[:3]:
  for dr in ('forward','reverse'):
   sub=copy.deepcopy(h);sub.episodes=[copy.deepcopy(h.episodes[graph['owners'][j]]) for j in (a,b)];sub.episode_epochs=[0,0]
   wb=thash(sub.w_ca3_seq);report={};idx=sub.swr_replay(learn=True,direction=dr,transition_policy='provenance_only',transition_report=report)
   assert idx==([0,1] if dr=='forward' else [1,0]) and report['accepted']==1 and report['skipped']==0
   swrs.append(dict(edge=[a,b],direction=dr,report=report,weight_changed=thash(sub.w_ca3_seq)!=wb))
 return dict(graph=graph,expected_edges=truth,resident_edges=resident_edges,live_dht=sorted(d.episodes_vsa),resident_ids=[e[5].get('dht_episode_id') for e in h.episodes],paths=paths,gamma_steps=gamma,fillers=fillers,correct=correct,swrs=swrs)
def train(a,seed,kind,scenario,tag,paths,meta):
 c=core(a,seed);h=c.life.hippo.episodic
 if scenario in ('dht','both'):h.vsa_dht.shard_capacity=10
 if scenario in ('resident','both'):h.max_episodes=10
 run=f'wave08-seed{seed}-{kind}-{scenario}-pass0';ledger=Ledger(run);witness={};rows=[];sll=int(c.spiking_language_loop.total_updates)
 original_prepare=c._prepare_language_query;original_token=c._language_token_components;original_credit=c.life.record_credit;original_store=h.store_episode
 for f,w in schedule(c,a,paths,kind,seed):
  p=copy.deepcopy(w.pair);offset=w.offset;sha,line=meta[f,w.row.cursor]
  # Safe causal byte context from wave05, identical in both tagged and stock.
  txt,_=cue(w.row.prompt,c._id_to_token_raw,c.encode_text(w.row.answer)[:offset],a.chunk)
  p.stimulus_ids=c.encode_text(txt);occ=occurrence(sha,w.row.cursor,line,offset)
  item=dict(file=f,occurrence=occ,event=p.event_address,stimulus_ids=p.stimulus_ids,targets=p.response_ids+([c.eos_token_id] if p.is_final else []),content_len=len(p.response_ids),final=p.is_final,query=None,credits=[],stores=[],before=clock(c))
  token_state={}
  def prep(*args,**kwargs):
   before=clock(c);r=original_prepare(*args,**kwargs);after=clock(c);st=c.life._last_hippo.hippo
   item['query']=dict(before=before,after=after,hashes=[thash(x) for x in (st.ec,st.dg,st.ca3,h._context_ema)],input_sha=thash(args[1]),resolved_sha=thash(c._decoder_query(r[0],r[1])))
   return r
  def tok(*args,**kwargs):
   before=clock(c);out=original_token(*args,**kwargs);after=clock(c);co=out[1]
   token_state.update(before=before,after=after,frames=[int(f.tick_id) for f in co.zone_event_frames],physical_input_sha=thash(co.presented_input),terminal_hashes=[thash(getattr(c.life._last_hippo.hippo,k)) for k in ('ec','dg','ca3')]+[thash(h._context_ema)])
   return out
  def credit(*args,**kwargs):
   item['credits'].append(dict(**token_state,receipt=copy.deepcopy(kwargs['learning_receipt'])));return original_credit(*args,**kwargs)
  def store(ec,dg,ca3,*args,**kwargs):
   p0=kwargs.get('language_payload');ctx=kwargs.get('context')
   st=dict(tick=clock(c),onset_hashes=[thash(x) for x in (ec,dg,ca3,ctx)],receipt=copy.deepcopy(p0['learning_receipt']),before=len(h.episodes),key_sha=digest(p0['key'].encode()))
   assert kwargs.get('chronology') is None and p0['target_ids']==item['targets'] and before_write(item,item['targets'],st)
   ch=ledger.plan(occ,item['content_len'],item['final'],item['query']['before'],st['tick'])
   item['planned_chronology']=ch
   if tag and ch is not None:kwargs['chronology']=ch
   st['chronology']=kwargs.get('chronology')
   accepted=original_store(ec,dg,ca3,*args,**kwargs);st.update(accepted=bool(accepted),after=len(h.episodes))
   if accepted:
    ep=h.episodes[-1];payload=ep[5];eid=payload['dht_episode_id']
    st.update(eid=eid,stored_receipt=payload['learning_receipt'],stored_hashes=[thash(x) for x in (*ep[:3],payload['query_context'])],native_address_verified=h.check_language_owner_addresses([(len(h.episodes)-1,ep,eid)])[len(h.episodes)-1],has_chronology=len(ep)>6)
    assert _episode_chronology(ep)==st['chronology']
    if tag and ch is not None:
     witness[eid]=dict(chronology=ch,hashes=[thash(t.flatten()) for t in (*ep[:3],payload['query_context'],payload['query'])],codes=h.vsa_dht.episode_slot_codes[eid],occurrence=occ,receipt=st['stored_receipt'])
   item['stores'].append(st);return accepted
  c._prepare_language_query=prep;c._language_token_components=tok;c.life.record_credit=credit;h.store_episode=store
  try:result=c.train_wave_with_neuromodulator_reward([p],wave_idx=len(rows)+1,training_modules='hippocampus',query_preparation_mode='consistent')
  finally:c._prepare_language_query=original_prepare;c._language_token_components=original_token;c.life.record_credit=original_credit;h.store_episode=original_store
  item.update(after=clock(c),blocked=result['physiology_blocked_pairs'],report_receipts=result['pair_training_statuses'][0]['token_credit_receipts'])
  item['certified']=certify(item,item['targets']);assert item['certified']
  ledger.commit(occ,item['content_len'],item['final'],item['query']['before'],item['stores'][0]['tick'],item['planned_chronology'])
  rows.append(item)
 assert int(c.spiking_language_loop.total_updates)==sll and replay_ledger(run,rows).last==ledger.last
 output=dict(seed=seed,schedule=kind,scenario=scenario,tag=tag,run=run,rows=rows,physical_ticks=clock(c),weight_sha=thash(h.w_ca3_seq),witness=witness)
 if tag:output['replay']=native_side(c,run,rows,witness)
 print(seed,kind,scenario,tag,len(rows),clock(c),len(witness),len(output.get('replay',{}).get('expected_edges',{})),flush=True)
 return output
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);paths,meta=fixtures(a);runs=[]
 for seed in a.seeds:
  for kind in ('grouped','interleaved','shuffled'):
   for scenario in ('full','dht','resident','both'):runs.append(train(a,seed,kind,scenario,True,paths,meta))
   runs.append(train(a,seed,kind,'full',False,paths,meta))
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,chunk=a.chunk,runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(runs),sum(r['physical_ticks'] for r in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk',type=int,default=2);p.add_argument('--seeds',type=int,nargs='+',default=[97,98]);run(p.parse_args())
