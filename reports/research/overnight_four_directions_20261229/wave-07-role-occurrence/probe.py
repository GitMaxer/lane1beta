import argparse,json,subprocess,time,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from occurrence import analyze,verify,digest
from fixtures import MAP,CASES
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().float().tolist()
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
 assert len(set(x))==1;return x[0]
def core(a,seed,order,*,train=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 if not train:
  c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 b=c.role_filler_binder;assert not b.dynamic_stdp_role_map
 for role,filler in MAP if order=='forward' else reversed(MAP):
  assert b.register_emergent_stdp_bindings({role:(filler,.9)})==1
 return c
@torch.no_grad()
def case(a,seed,i,order,arm,mode):
 c=core(a,seed,order);b=c.role_filler_binder;family,txt=CASES[i]
 ids=c.encode_text(txt);receipt=analyze(b,txt,ids,c._id_to_token_raw);assert verify(receipt,b,txt,ids,c._id_to_token_raw)
 native=b.extract_slot_bindings(txt);native_rewrite=b.rewrite_utterance_to_canonical_for_ca3(txt,native)
 raw=c.compute_stimulus_vec64(ids);before=clock(c);frames=[];selections=[];canon=[]
 original_tick=c.life.tick;original_rewrite=b.rewrite_utterance_to_canonical_for_ca3;original_select=c.compute_clause_attractor_poles
 def rewrite(text,bind):
  r=original_rewrite(text,bind);canon.append(dict(text=text,bindings=bind,result=r));return r
 def select(*args,**kwargs):
  p=original_select(*args,**kwargs);selections.append(dict(indices=c.last_selected_ca3_pole_indices,hashes=[thash(v) for v in p]));return p
 def tick(owner,x,*args,**kwargs):
  no=clock(owner);o=original_tick(owner,x,*args,**kwargs);assert clock(owner)==no+1 and torch.equal(c.life.action_context,x)
  f=o.zone_event_frames[0];assert int(f.tick_id)==clock(owner)
  h=c.life._last_hippo.hippo
  frames.append(dict(tick=clock(owner),sha={k:thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,dg=h.dg,ca3=h.ca3,context=c.life.hippo.episodic._context_ema,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()}))
  return o
 b.rewrite_utterance_to_canonical_for_ca3=rewrite;c.compute_clause_attractor_poles=select;c.life.tick=tick
 # Explicit same existing native argument; only the mapping adapter differs.
 chosen_map=native if arm=='stock' else receipt['bindings']
 r=c._prepare_language_query(txt,raw,fast=True,hippocampal_learning_override=False,role_filler_bindings=chosen_map,query_preparation_mode=mode)
 assert len(canon)==len(selections)==1 and canon[0]['result']==(native_rewrite if arm=='stock' else receipt['canonical'])
 assert len(frames)==len(r[1])+1 and clock(c)-before==len(frames) and not c.life.hippo.episodic.episodes and int(c.spiking_language_loop.total_updates)==0
 if len(r[1])==1:assert thash(r[0])==frames[0]['sha']['input']
 return dict(seed=seed,index=i,family=family,source=txt,order=order,arm=arm,mode=mode,receipt=receipt,stock_bindings=native,stock_rewrite=native_rewrite,canon=canon[0],selection=selections[0],query_sha=thash(c._decoder_query(r[0],r[1])),query=data(c._decoder_query(r[0],r[1])),raw_sha=thash(raw),frames=frames)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];t0=time.monotonic()
 for seed in a.seeds:
  for i in range(len(CASES)):
   for order in ('forward','reverse'):
    for arm in ('stock','guard'):
     for mode in ('native','consistent'):rows.append(case(a,seed,i,order,arm,mode))
   print(seed,i,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,rows=rows,physical_ticks=sum(len(r['frames']) for r in rows),sll_updates=0),f,allow_nan=False,separators=(',',':'),ensure_ascii=False);f.write('\n')
 print('done',len(rows),sum(len(r['frames']) for r in rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[91,92]);run(p.parse_args())
