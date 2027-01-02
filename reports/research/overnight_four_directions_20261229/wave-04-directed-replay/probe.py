import argparse,copy,hashlib,json,random,subprocess,time
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.memory.address_diagnostics import audit_dht_transition_provenance,audit_chronological_replay_candidate
from direct import build_graph,count_prefixes,admit_seed,path,replay_native,thash,prefix_key,digest
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
TRAJ=(
 ('the amber door','a brass key','the lock clicks','the door opens'),
 ('the blue door','a brass key','the lock clicks','the door closes'),
 ('the station','the train arrives','the passenger enters','the train leaves'),
 ('the station','the bus arrives','the passenger enters','the bus leaves'),
 ('record A','the marker appears','the signal turns green','the record archived'),
 ('record B','the marker appears','the signal turns red','the record archived'),
 ('the copper cup','the lid moves','the water fills','the cup rests'),
 ('the copper cup','the lid moves','the water fills','the cup rests'))
UNKNOWN=(('the amber door','a silver key','the lock clicks','the door opens'),('the station','the tram arrives','the passenger enters','the tram leaves'))
STATES={'central':(.5,.5,.5),'low':(.125,.125,.5),'high':(.875,.875,.5)}
def core(a,seed):
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 return c
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def data(t):return t.detach().cpu().flatten().tolist()
def vec(x):return torch.tensor(x,dtype=torch.float32)
@torch.no_grad()
def capture(a,seed,seq,state):
 c=core(a,seed);h=c.life.hippo.episodic;bundles=[]
 original=c.life.modulator_bundle
 def actuator(owner,bundle=None):
  out=original(owner,bundle)
  if bundle is not None:
   out.update(dict(zip(('ach','ne','da'),STATES[state])))
   bundles.append([float(out[k]) for k in ('ach','ne','da','ado','f_mod')])
  return out
 c.life.modulator_bundle=actuator
 rows=[]
 for text in seq:
  ids=c.encode_text(text);q=c.compute_stimulus_vec64(ids);before=clock(c);pre=h._context_ema.detach().clone()
  out=c.life.tick(c,q,hippocampal_learning_override=False);after=clock(c)
  z=c.life._last_hippo.hippo;ctx=h._context_ema.detach().clone()
  assert [y-x for x,y in zip(before,after)]==[1,1,1] and torch.equal(c.life.action_context,q)
  assert len(out.zone_event_frames)==1 and int(out.zone_event_frames[0].tick_id)==after[0]
  assert torch.equal(ctx,.7*pre+.3*z.ec.detach().mean(0))
  codes=h.modality_codes(z.ec,dg=z.dg,ca3=z.ca3,context=ctx)
  rows.append(dict(text=text,ids=ids,q=data(q),ec=data(z.ec),dg=data(z.dg),ca3=data(z.ca3),context=data(ctx),hashes=[thash(t.flatten()) for t in (z.ec,z.dg,z.ca3,ctx,q)],codes=codes,clock=after,chem=bundles[-1]))
 assert int(c.spiking_language_loop.total_updates)==0 and not h.episodes and len(bundles)==len(rows)
 return rows
def make_bank(a,seed,refs,order,*,dht_capacity=None,replay_capacity=None):
 h=core(a,seed).life.hippo.episodic;witness={};labels={};by_label={}
 if dht_capacity is not None:h.vsa_dht.shard_capacity=dht_capacity
 if replay_capacity is not None:h.max_episodes=replay_capacity
 for f,j in order:
  rows=refs[f];r=rows[j]
  # Namespace commitment includes the independently captured stream manifest.
  manifest=dict(seed=seed,stream=f,events=[dict(ids=x['ids'],clock=x['clock'],hashes=x['hashes']) for x in rows])
  source=digest(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode())
  ch=dict(source_sha256=source,trajectory_id=f'capture-{seed}-{f}',step=j,tick=r['clock'][0],previous_tick=rows[j-1]['clock'][0] if j else None)
  i=h.vsa_dht.next_ep_id
  # Only metadata payload to use native owner/address checks. This is not a language target training run.
  assert h.store_episode(vec(r['ec']),vec(r['dg']),vec(r['ca3']),.5,.1,context=vec(r['context']),chronology=ch,language_payload={'query':vec(r['q']),'target_ids':r['ids'],'key':f'{source}:{j}','query_context':vec(r['context'])})
  assert h.episodes[-1][5]['dht_episode_id']==i
  assert tuple(tuple(x) for x in r['codes'])==h.vsa_dht.episode_slot_codes[i]
  witness[i]=dict(chronology=ch,prefix=prefix_key(rows[:j+1]),hashes=r['hashes'],codes=r['codes'])
  labels[i]=(f,j);by_label[f,j]=i
 return h,witness,labels,by_label
def expected(f,j,direction,by_label):
 d=1 if direction=='forward' else -1
 return [by_label[f,k] for k in (j,j+d,j+2*d) if 0<=k<4]
def metrics(ids,target,labels,direction):
 d=1 if direction=='forward' else -1
 edge_types=[]
 for x,y in zip(ids,ids[1:]):
  a,b=labels[x],labels[y]
  edge_types.append('cross' if a[0]!=b[0] else ('correct' if b[1]-a[1]==d else ('reverse' if b[1]-a[1]==-d else 'skip')))
 return dict(ids=ids,exact=ids==target,edge_types=edge_types,seed_correct=bool(ids and target and ids[0]==target[0]))
def local_swr(h,ids,graph,direction):
 if not ids:return None
 sub=copy.deepcopy(h)
 idx=[graph['owners'][i] for i in ids]
 ordered=idx if direction=='forward' else idx[::-1]
 sub.episodes=[copy.deepcopy(h.episodes[i]) for i in ordered];sub.episode_epochs=[h.episode_epochs[i] for i in ordered]
 sub.cfg.n_replay_batch=len(ids)
 expect=sub.w_ca3_seq.clone()
 for a,b in zip(ids,ids[1:]):
  before,after=(a,b) if direction=='forward' else (b,a)
  pre=h.episodes[graph['owners'][before]][2].mean(0);post=h.episodes[graph['owners'][after]][2].mean(0)
  dw=torch.outer(post,pre)/max(1.,float(post.sum()));dw.fill_diagonal_(0.)
  expect=(expect+.03*dw).clamp(-1.,1.)
 start=thash(sub.w_ca3_seq);report={}
 chosen=sub.swr_replay(learn=True,direction=direction,transition_policy='provenance_only',transition_report=report)
 assert [sub.episodes[i][5]['dht_episode_id'] for i in chosen]==ids
 return dict(ids=ids,report=report,exact_weights=torch.equal(expect,sub.w_ca3_seq),changed=start!=thash(sub.w_ca3_seq),weight_sha=thash(sub.w_ca3_seq))
@torch.no_grad()
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);physical=0;banks=[];queries=[];oracle=[];local=[];captures=[];t0=time.monotonic()
 for seed in (75,76):
  refs=[capture(a,seed,s,'central') for s in TRAJ];physical+=sum(map(len,refs))
  qcases=[]
  for state in STATES:
   for f,seq in enumerate(TRAJ):
    rows=capture(a,seed,seq,state);physical+=len(rows);qcases.append(dict(state=state,family=f,rows=rows))
  for f,seq in enumerate(UNKNOWN):
   rows=capture(a,seed,seq,'central');physical+=len(rows);qcases.append(dict(state='unknown',family=100+f,rows=rows))
  captures.append(dict(seed=seed,refs=refs,queries=qcases))
  grouped=[(f,j) for f in range(8) for j in range(4)];inter=[(f,j) for j in range(4) for f in range(8)]
  shuffled=grouped.copy();random.Random(seed).shuffle(shuffled)
  for schedule,order in [('grouped',grouped),('interleaved',inter),('shuffled',shuffled)]:
   h,witness,labels,by_label=make_bank(a,seed,refs,order);dht=h.vsa_dht
   graph=build_graph(h,witness);multiplicity=count_prefixes(witness)
   assert len(graph['owners'])==32 and len(graph['next'])==24
   audit=audit_dht_transition_provenance(h);swr_audit=audit_chronological_replay_candidate(h,'forward')
   banks.append(dict(seed=seed,schedule=schedule,witness=witness,labels=labels,graph=graph,audit=audit,swr_expected={k:swr_audit[k] for k in ('native','candidate','attested_bank_pairs')},adj=dht.ppr_adj))
   for f,j in grouped:
    eid=by_label[f,j]
    for direction in ('forward','reverse'):
     target=expected(f,j,direction,by_label)
     mode='temporal_sequence' if direction=='forward' else 'retro'
     native=dht.route_contextual_replay(cue_modality=mode,seed_episode_ids=[eid],replay_inactivation_threshold=0.)
     directed=path(graph,eid,direction);rr=replay_native(dht,directed,direction,witness)
     oracle.append(dict(seed=seed,schedule=schedule,family=f,pos=j,direction=direction,target=target,stock=metrics(native['replayed_episode_sequence'],target,labels,direction),stock_fidelity=native['replay_unbind_fidelity'],candidate=metrics(directed,target,labels,direction),receipt=rr))
     if (direction=='forward' and j==0) or (direction=='reverse' and j==3):
      local.append(dict(seed=seed,schedule=schedule,family=f,direction=direction,**local_swr(h,directed,graph,direction)))
   for qc in qcases:
    for j,r in enumerate(qc['rows']):
     prefix=qc['rows'][:j+1];key=prefix_key(prefix)
     # Independent scoring oracle only: reference captures, not candidate algorithm.
     targets=[by_label[f,k] for f,refs0 in enumerate(refs) for k in range(4) if prefix_key(refs0[:k+1])==key]
     licensed=targets[0] if len(targets)==1 else None
     ret=dht.retrieve_multiprobe(r['codes'],ca1_mismatch=.35,top_k=5)
     admitted=admit_seed(ret['top_episode_ids'],prefix,witness,graph,multiplicity)
     for direction in ('forward','reverse'):
      target=expected(*labels[licensed],direction,by_label) if licensed is not None else []
      mode='temporal_sequence' if direction=='forward' else 'retro'
      native=dht.route_contextual_replay(cue_modality=mode,query_slot_codes=r['codes'],replay_inactivation_threshold=0.)
      directed=path(graph,admitted,direction);rr=replay_native(dht,directed,direction,witness)
      queries.append(dict(seed=seed,schedule=schedule,family=qc['family'],state=qc['state'],pos=j,direction=direction,targets=targets,target=target,returned=ret['top_episode_ids'],admitted=admitted,stock=metrics(native['replayed_episode_sequence'],target,labels,direction),stock_fidelity=native['replay_unbind_fidelity'],candidate=metrics(directed,target,labels,direction),receipt=rr,inspected=ret['inspected_records']))
   print(seed,schedule,'physical',physical,'sec',round(time.monotonic()-t0,1),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,physical_ticks=physical,sll_updates=0,banks=banks,oracle=oracle,queries=queries,local_swr=local,captures=captures,elapsed=time.monotonic()-t0),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',physical,len(oracle),len(queries),len(local))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
