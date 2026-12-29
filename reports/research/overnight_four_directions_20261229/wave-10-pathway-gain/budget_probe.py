import argparse,copy,json,subprocess
from pathlib import Path
from collections import Counter
import torch
import probe
from budget import choose,mismatch_for,admit
from ziwago.organism.trainer_handoff import runtime_source_sha256
@torch.no_grad()
def capture(c,snapshot,q,i,state,noise,seed,warm,wh):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==32 and probe.weights(h)==wh
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 for j in range(warm):c.life.tick(c,q[j%len(probe.SOURCES)],hippocampal_learning_override=False)
 x=probe.perturb(q[i],seed,i,noise);original=c.life.modulator_bundle;applied=[]
 def mod(owner,bundle=None):
  result=original(owner,bundle)
  if bundle is not None:applied.append({k:float(result[k]) for k in ('ach','ne','da','ado')})
  return result
 c.life.modulator_bundle=mod
 try:c.life.tick(c,x,hippocampal_learning_override=False)
 finally:del c.life.modulator_bundle
 assert len(applied)==1 and probe.clock(c)==33+warm and probe.weights(h)==wh
 out=c.life._last_hippo.hippo;ctx=h._context_ema
 return dict(source=i,source_sha=probe.digest((*probe.SOURCES,*probe.UNKNOWN)[i].encode()),known=i<len(probe.SOURCES),state=state,noise=noise,warm=warm,ticks=warm+1,chem=applied[0],mismatch=float(out.mismatch),q=probe.data(x),ec=probe.data(out.ec),dg=probe.data(out.dg),ca3=probe.data(out.ca3),context=probe.data(ctx),codes=h.modality_codes(out.ec,dg=out.dg,ca3=out.ca3,context=ctx))
@torch.no_grad()
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);runs=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,_,wh=probe.train(c,q);snap=c.export_runtime_state()
  h=copy.deepcopy(c.life.hippo.episodic);d=h.vsa_dht;witness={};ref=[]
  for i in range(len(probe.SOURCES)):
   x=capture(c,snap,q,i,'mid',0.,seed,0,wh);ref.append(x)
   eid=d.next_ep_id
   assert h.store_episode(torch.tensor(x['ec']),torch.tensor(x['dg']),torch.tensor(x['ca3']),.5,.1,context=torch.tensor(x['context']),language_payload={'query':torch.tensor(x['q']),'target_ids':[4077],'key':x['source_sha']})
   ep=h.episodes[-1];assert ep[5]['dht_episode_id']==eid and h.check_language_owner_addresses([(len(h.episodes)-1,ep,eid)])[len(h.episodes)-1]
   assert d.episode_slot_codes[eid]==tuple(tuple(z) for z in x['codes'])
   witness[eid]=x['source_sha']
  counts=Counter(witness.values());cal=[capture(c,snap,q,i,state,.10,seed,1,wh) for i in range(len(probe.SOURCES)) for state in probe.STATES]
  refm=[x['mismatch'] for x in cal];rows=[]
  for i in range(len(q)):
   for state in probe.STATES:
    for noise in ((0.,.20) if i<len(probe.SOURCES) else (0.,)):
     x=capture(c,snap,q,i,state,noise,seed,2,wh);source=x['source_sha'];codes=x['codes'];target=next((k for k,v in witness.items() if v==source),None)
     # For scoring, source target is looked up only after observing actual
     # native retrieval; acceptance uses exclusively returned candidate IDs.
     budgets={'stock':d.adaptive_num_probes(x['mismatch']),'fixed2':2,'percentile':choose(x['mismatch'],refm),'ne':choose(x['mismatch'],refm,x['chem']['ne'])}
     ret={};by_budget={}
     for name,p in budgets.items():
      rr=d.retrieve_multiprobe(codes,ca1_mismatch=mismatch_for(p),top_k=5);assert rr['n_probes_used']==p
      ret[name]=dict(**rr,admitted=admit(rr['top_episode_ids'],source,witness,counts),target=target)
     arm=ret['ne'];fallback=arm['admitted'] is None and arm['n_probes_used']<4
     if fallback:
      rr=d.retrieve_multiprobe(codes,ca1_mismatch=mismatch_for(4),top_k=5);r2=dict(**rr,admitted=admit(rr['top_episode_ids'],source,witness,counts),target=target)
      r2['inspected_records']+=arm['inspected_records'];r2['fallback']=True;ret['progressive']=r2
     else:ret['progressive']=dict(arm,fallback=False)
     x['results']=ret;rows.append(x)
  runs.append(dict(seed=seed,training=r,reference=ref,calibration=cal,rows=rows,witness=witness,local_stores=len(witness),local_ca3_writes=32,physical_ticks=32+sum(x['ticks'] for x in ref+cal+rows)))
  print(seed,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=probe.SOURCES,unknown=probe.UNKNOWN,runs=runs,physical_ticks=sum(x['physical_ticks'] for x in runs),local_ca3_writes=sum(x['local_ca3_writes'] for x in runs),local_stores=sum(x['local_stores'] for x in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',sum(x['physical_ticks'] for x in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[127,128]);run(p.parse_args())
