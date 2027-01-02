import argparse,json,random,subprocess,time
from pathlib import Path
import torch
from probe import PIN,ASSETS,TRAJ,UNKNOWN,STATES,core,capture,make_bank,digest,vec,metrics
from direct import build_graph,count_prefixes,admit_seed,path,replay_native,prefix_key
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def aux_codes(h,rows,ordered):
 r=rows[-1];dht=h.vsa_dht
 q=vec(r['q']);x=torch.nn.functional.pad(q.unsqueeze(0),(0,max(0,h.cfg.n_ec-q.numel())))[:,:h.cfg.n_ec]
 anchor=dht.vector_to_block_code(h.encode_ec(h._prepare_waking_ec(x)),0)
 if not ordered:return [anchor,*r['codes'][1:]]
 # Context available before current cue; zero for no predecessor, last
 # observed ingress for one, directional difference for two or more.
 history=rows[:-1]
 v=(vec(history[-1]['q'])-vec(history[-2]['q']) if len(history)>=2 else vec(history[0]['q']) if history else torch.zeros_like(q))
 return [anchor,*r['codes'][1:3],dht.vector_to_block_code(v.unsqueeze(0),3)]

def true_path(f,j,direction,by_label,eligible):
 d=1 if direction=='forward' else -1
 ids=[]
 for k in (j,j+d,j+2*d):
  if not 0<=k<4:break
  i=by_label[f,k]
  if i not in eligible:break
  ids.append(i)
 return ids
@torch.no_grad()
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);physical=0;records=[];banks=[];captures=[];t0=time.monotonic()
 for seed in (77,78):
  refs=[capture(a,seed,s,'central') for s in TRAJ];physical+=sum(map(len,refs))
  qcases=[]
  for state in STATES:
   for f,seq in enumerate(TRAJ):
    rows=capture(a,seed,seq,state);physical+=len(rows);qcases.append(dict(state=state,family=f,rows=rows))
  for f,seq in enumerate(UNKNOWN):
   rows=capture(a,seed,seq,'central');physical+=len(rows);qcases.append(dict(state='unknown',family=100+f,rows=rows))
  captures.append(dict(seed=seed,refs=refs,queries=qcases))
  group=[(f,j) for f in range(8) for j in range(4)]
  inter=[(f,j) for j in range(4) for f in range(8)]
  shuffled=group.copy();random.Random(seed).shuffle(shuffled)
  for schedule,order in [('interleaved',inter),('shuffled',shuffled)]:
   for scenario,dc,rc in [('full',9600,512),('dht12',12,512),('replay12',9600,12),('both12',12,12)]:
    h,witness,labels,by_label=make_bank(a,seed,refs,order,dht_capacity=dc,replay_capacity=rc);dht=h.vsa_dht
    graph=build_graph(h,witness);multiplicity=count_prefixes(witness)
    eligible={ep[5]['dht_episode_id'] for ep in h.episodes if ep[5].get('dht_episode_id') in dht.episodes_vsa}
    assert set(graph['owners'])==eligible
    truth_edges={by_label[f,j]:by_label[f,j+1] for f in range(8) for j in range(3) if {by_label[f,j],by_label[f,j+1]}.issubset(eligible)}
    assert graph['next']==truth_edges
    aux={name:core(a,seed).life.hippo.episodic.vsa_dht for name in ('anchor','ordered')}
    for x in aux.values():x.shard_capacity=dc
    for f,j in order:
     for name,v in aux.items():
      eid=v.store_composite_episode(aux_codes(h,refs[f][:j+1],name=='ordered'),salience=.5,ca1_mismatch=.1)
      assert eid==by_label[f,j]
    for v in aux.values():assert set(v.episodes_vsa)==set(dht.episodes_vsa)
    banks.append(dict(seed=seed,schedule=schedule,scenario=scenario,graph=graph,live=list(dht.episodes_vsa),resident=len(h.episodes),eligible=sorted(eligible),expected_edges=truth_edges,labels=labels,aux_memberships={k:v.index_size() for k,v in aux.items()},stock_memberships=dht.index_size()))
    for qc in qcases:
     for j,r in enumerate(qc['rows']):
      prefix=qc['rows'][:j+1];key=prefix_key(prefix)
      targets=[by_label[f,k] for f,ref in enumerate(refs) for k in range(4) if prefix_key(ref[:k+1])==key]
      licensed=targets[0] if len(targets)==1 else None
      live_target=licensed if licensed in eligible else None
      arms={}
      for arm,idx,codes in [('stock',dht,r['codes']),('anchor',aux['anchor'],aux_codes(h,prefix,False)),('ordered',aux['ordered'],aux_codes(h,prefix,True))]:
       ret=idx.retrieve_multiprobe(codes,ca1_mismatch=.35,top_k=5)
       admitted=admit_seed(ret['top_episode_ids'],prefix,witness,graph,multiplicity)
       rs={}
       for direction in ('forward','reverse'):
        target=true_path(*labels[live_target],direction,by_label,eligible) if live_target is not None else []
        ids=path(graph,admitted,direction);rr=replay_native(dht,ids,direction,witness)
        rs[direction]=dict(expected=target,metrics=metrics(ids,target,labels,direction),receipt=rr)
       arms[arm]=dict(returned=ret['top_episode_ids'],admitted=admitted,inspected=ret['inspected_records'],directions=rs)
      records.append(dict(seed=seed,schedule=schedule,scenario=scenario,state=qc['state'],family=qc['family'],pos=j,targets=targets,licensed=licensed,live_target=live_target,arms=arms))
    print(seed,schedule,scenario,'eligible',len(eligible),'edges',len(truth_edges),'physical',physical,'sec',round(time.monotonic()-t0,1),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=physical,sll_updates=0,banks=banks,observations=records,captures=captures,elapsed=time.monotonic()-t0),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',physical,len(records))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
