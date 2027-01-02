import argparse,json,subprocess,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from layout import digest,view,verify,ordered_layout,raw
from fixtures import PAIRS,PLAIN
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().float().tolist()
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
 assert len(set(x))==1;return x[0]
def core(a,seed,*,train=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 if not train:
  c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 return c
def structural_hook(c,source,arm,original):
 r=view(c,source);assert verify(c,source,r)
 notes=[]
 def prep(core,prompt,native,*,token_ids=None,phase=None,event_aligned=False):
  assert core is c and phase is None and not event_aligned
  if arm=='exact':
   q,rep=original(core,prompt,native,token_ids=r['ids'],phase=None,event_aligned=False);notes.append(dict(exact_ids=r['ids'],ordered_sha=thash(q)));return q,rep
  if arm=='layout':
   q,parts=ordered_layout(core,r['ids'],native)
   vocab,_,_=_worker_bpe_state();base=[int(vocab[_GPT2_BYTE_ENCODER[x]]) for x in raw(c._id_to_token_raw,r['ids'])]
   q2,parts2=ordered_layout(core,base,native);assert thash(q)==thash(q2) and parts==parts2
   notes.append(dict(exact_ids=r['ids'],parts=parts,ordered_sha=thash(q),same_bytes_alt_exact=True))
   # report shape consumed by normal finish_ordered_residual; no phase mode.
   return q,dict(prompt_ids=list(r['ids']),sensory_ids=list(r['ids']),phase_input_length=len(parts),native_pole=native.detach().cpu().numpy().copy(),ordered_pole=q.detach().cpu().numpy().copy(),ordered_input=q.detach().cpu().numpy().copy(),phase_shift=None)
  return original(core,prompt,native,token_ids=token_ids,phase=phase,event_aligned=event_aligned)
 return prep,r,notes
@torch.no_grad()
def case(a,seed,i,side,arm,plain=False,public=False):
 c=core(a,seed);name,l,r=(PLAIN if plain else PAIRS)[i];source=(l,r)[side];ids=c.encode_text(source);rawq=c.compute_stimulus_vec64(ids)
 original_qp=qp.prepare_ordered_residual_input;mode='native' if arm=='native' else 'consistent'
 policy=arm if not plain and arm in ('exact','layout') else 'stock'
 hook,receipt,notes=structural_hook(c,source,policy,original_qp)
 orig_tick=c.life.tick;frames=[];query=[];orig_prepare=c._prepare_language_query
 def tick(owner,x,*args,**kwargs):
  before=clock(owner);o=orig_tick(owner,x,*args,**kwargs);assert clock(owner)==before+1 and torch.equal(c.life.action_context,x)
  f=o.zone_event_frames[0];assert int(f.tick_id)==clock(owner);h=c.life._last_hippo.hippo;ctx=c.life.hippo.episodic._context_ema
  frames.append(dict(tick=clock(owner),sha={k:thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()},vectors={k:data(v) for k,v in dict(ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx).items()}))
  return o
 def capture(*args,**kwargs):
  before=clock(c);out=orig_prepare(*args,**kwargs);after=clock(c)
  v=c._decoder_query(out[0],out[1]);query.append(dict(before=before,after=after,sha=thash(v),q=data(v),poles=[thash(x) for x in out[1]],selected=list(c.last_selected_ca3_pole_indices),raw_sha=thash(args[1])))
  return out
 c.life.tick=tick;c._prepare_language_query=capture;qp.prepare_ordered_residual_input=hook
 try:
  if public:
   c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw));result=c.pure_neural_generate_response(source,max_tokens=1,query_preparation_mode=mode)
   out=dict(route=result.get('generation_route'),finish=result.get('generation_finish_reason'),tokens=result.get('generated_tokens_count'),response=result.get('pure_weight_generated_response'),physical=result.get('physical_metrics_available'))
  else:
   c._prepare_language_query(source,rawq,fast=True,hippocampal_learning_override=False,query_preparation_mode=mode);out=None
 finally:qp.prepare_ordered_residual_input=original_qp
 assert len(query)==1 and clock(c)==len(frames) and query[0]['after']-query[0]['before']>=2 and int(c.spiking_language_loop.total_updates)==0
 if policy!='stock' and len(query[0]['poles'])==1:assert len(notes)==1 and query[0]['sha']==frames[0]['sha']['input']
 return dict(seed=seed,pair=i,name=name,side=side,arm=arm,policy=policy,plain=plain,public=public,receipt=receipt,notes=notes,query=query[0],frames=frames,output=out)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];t0=time.monotonic()
 for seed in a.seeds:
  for plain,n in ((False,len(PAIRS)),(True,len(PLAIN))):
   for i in range(n):
    for side in (0,1):
     for arm in ('native','consistent','exact','layout'):rows.append(case(a,seed,i,side,arm,plain))
    print(seed,plain,i,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,rows=rows,physical_ticks=sum(len(r['frames']) for r in rows)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),sum(len(r['frames']) for r in rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[103,104]);run(p.parse_args())
