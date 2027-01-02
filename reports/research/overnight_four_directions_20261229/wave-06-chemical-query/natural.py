import argparse,json,subprocess,time
from pathlib import Path
import torch
from probe import core,clock,bundle,bankhash,data,thash,digest,PIN,ASSETS
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from gate import gate
SOURCES=('archive reference identifier 猫','archive reference identifier 狗','the doctor follows the pilot','the pilot follows the doctor')
HISTORY={'repeat':('A red archive marker',),'alternate':('A red archive marker','A cold ocean current')}
@torch.no_grad()
def case(a,seed,source,history,arm):
 c,owners=core(a,seed);ro=c.dendritic_plateau_readout;before_bank=bankhash(ro);history_vectors=[c.compute_stimulus_vec64(c.encode_text(t)) for t in HISTORY[history]]
 receipts=[];original_bundle=c.life.modulator_bundle
 def mod(owner,raw=None):
  result=original_bundle(owner,raw)
  if raw is not None:
   receipts.append(dict(tick=clock(owner) if owner.chemistry.tick==owner.moe_cortex.global_clock_tick else int(owner.chemistry.tick),raw=[float(raw[k]) for k in ('ach','ne','da','f_mod')],applied=[float(result[k]) for k in ('ach','ne','da','f_mod')],owner=[float(getattr(owner.chemistry.s,k)) for k in ('ach','ne','da')]))
   assert receipts[-1]['raw'][:3]==receipts[-1]['owner']
  return result
 c.life.modulator_bundle=mod
 for j in range(a.warm):
  c.life.tick(c,history_vectors[j%len(history_vectors)],hippocampal_learning_override=False)
  assert clock(c)==j+1 and c.chemistry.phase=='awake'
 assert len(receipts)==a.warm
 start=bundle(c);pre_ctx=thash(c.life.hippo.episodic._context_ema)
 original_finish=qp.finish_ordered_residual;original_tick=c.life.tick;frames=[];detail=[]
 def finish(core0,native,raw,report=None):
  stock,rep=original_finish(core0,native,raw,report)
  sensor=torch.as_tensor(rep['lexical_transmitted'],dtype=native.dtype,device=native.device)
  assert bundle(c)==start and clock(c)==a.warm
  chosen,angle=gate(native,sensor,start['ach'])
  result=chosen if arm=='gated' else stock
  detail.append(dict(native=data(native),sensor=data(sensor),stock=data(stock),gated=data(chosen),angle=angle))
  return result,rep
 def tick(owner,x,*args,**kwargs):
  out=original_tick(owner,x,*args,**kwargs)
  assert torch.equal(owner.life.action_context,x)
  f=out.zone_event_frames[0];assert int(f.tick_id)==clock(owner)
  h=owner.life._last_hippo.hippo
  frames.append(dict(tick=clock(owner),q=data(x),sha={k:thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,ec_gated=h.ec_gated,dg=h.dg,ca3=h.ca3,context=c.life.hippo.episodic._context_ema,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()}))
  return out
 c.life.tick=tick;qp.finish_ordered_residual=finish
 try:r=c._prepare_language_query(source,c.compute_stimulus_vec64(c.encode_text(source)),fast=True,hippocampal_learning_override=False,query_preparation_mode='consistent')
 finally:qp.finish_ordered_residual=original_finish
 assert clock(c)==a.warm+2 and len(receipts)==a.warm+2 and len(frames)==2 and len(detail)==1
 assert frames[0]['sha']['input']==thash(r[0]) and bankhash(ro)==before_bank and not c.life.hippo.episodic.episodes and int(c.spiking_language_loop.total_updates)==0
 return dict(seed=seed,source=source,history=history,arm=arm,start=start,pre_ctx=pre_ctx,bank=before_bank,receipts=receipts,detail=detail[0],query=data(r[0]),frames=frames,selected=c.last_selected_ca3_pole_indices)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];t0=time.monotonic()
 for seed in (85,86):
  for source in SOURCES:
   for hist in HISTORY:
    for arm in ('consistent','gated'):
     rows.append(case(a,seed,source,hist,arm))
   print(seed,source,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,warm=a.warm,rows=rows,physical_ticks=(a.warm+2)*len(rows)),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),(a.warm+2)*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--warm',type=int,default=64);run(p.parse_args())
