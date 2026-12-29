"""Public synthetic full-vocab native role CPU-acquired owner CPU/T4 portability."""
import argparse,dataclasses,functools,hashlib,json,random,time,traceback,sys,subprocess
# Two isolated processes on one host/build; guard controls entire process group.
if "--pair" in sys.argv:
 args=[x for x in sys.argv[1:]if x!="--pair"]
 for mode in (["--draw-mode","capture"],["--gpu","--draw-mode","stock"],["--gpu","--draw-mode","replay"]):
  rc=subprocess.run([sys.executable,__file__,*args,*mode],check=False).returncode
  if rc:sys.exit(rc)
 sys.exit(0)
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.query_preparation import fit_phase_map,validate_phase_map
from ziwago.cognition.language.role_alignment import fit_alignment,paired_query
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--draw-mode',choices=('capture','stock','replay'),required=True);a=p.parse_args()
seed=1979
torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
if a.gpu:
 assert torch.cuda.is_available();torch.cuda.manual_seed_all(seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def emit(x):print(json.dumps({"device":a.draw_mode,"actual_device":"cuda"if a.gpu else "cpu",**x},allow_nan=False),flush=True)
def mix_code(key,j):
 return int.from_bytes(hashlib.blake2b(str(key).encode('ascii')+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
def address(token_ids,normalize=True):
 seq=list(map(int,token_ids));unique={}
 for i,t in enumerate(seq):
  if t not in unique:unique[t]=(seq[i-1]if i else -1,seq[i+1]if i+1<len(seq)else -2)
 out=torch.zeros(2048,dtype=torch.float32);used=set()
 for t in sorted(unique):
  prev,nxt=unique[t]
  for j,key in enumerate((t,(t,prev),(t,nxt))):
   if len(used)==2048:break
   b=mix_code(key,j)
   while b in used:b=(b+1)%2048
   used.add(b)
 out[list(used)]=1.
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0)if normalize else out
ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(8,512),speech_representation='coincidence',collect_telemetry=False)
actual_geometry=[len(c.moe_cortex.columns),int(c.moe_cortex.columns[0].pyr.v_s.shape[-1])]
assert actual_geometry==[8,512],actual_geometry
ids=list(range(50257));c.spiking_language_loop.ensure_tokens(ids);check_vocab(c,ids)
names=('David','Mary');obj0,obj1,cal='pen','bowl','coin';cases=[]
for ass in (0,1):
 giver,receiver=names if ass==0 else names[::-1]
 for role in (0,1):
  answer=(giver,receiver)[role];target=c.encode_text(answer);assert len(target)==1
  for split,obj,form in [('train',obj0,'active'),('heldout',obj1,'active'),('heldout',obj0,'passive'),('heldout',obj1,'passive')]:
   prompt=(f'{giver} gave {receiver} a {obj}. 'if form=='active'else f'{receiver} received a {obj} from {giver}. ')+(f'Who gave the {obj}?'if role==0 else f'Who received the {obj}?')
   pair=f'{split}-{obj}-{form}-{ass}'
   cases.append(Case(f'{pair}-{role}','A',split,form,prompt,target[0],answer,pair,ass,role))
cases.sort(key=lambda x:(x.split!='train',x.pair,x.role));assert len(cases)==16
evaluation_cases=cases;assert len(evaluation_cases)==16
events=[];prompts=[]
for obj in (obj0,cal):
 for giver,receiver in (names,names[::-1]):
  active=f'{giver} gave {receiver} a {obj}.';inverse=f'{receiver} received a {obj} from {giver}.'
  events.append((c.encode_text(active),c.encode_text(inverse)))
  for role in (0,1):prompts.append(active+' '+(f'Who gave the {obj}?'if role==0 else f'Who received the {obj}?'))
alignment=fit_alignment(events);c.voice_phase_map=validate_phase_map(dict(fit_phase_map(c,prompts),alignment=alignment))
assert all(paired_query(q,c.voice_phase_map)==p for p,q in events)
original=c.pure_neural_generate_response
@functools.wraps(original)
def generate(*args,**kwargs):kwargs['query_preparation_mode']='paired';return original(*args,**kwargs)
c.pure_neural_generate_response=generate
def weights():
 r=c.dendritic_plateau_readout
 return {'W':sha(c.spiking_language_loop.w_projector.detach().cpu()),'dense':sha(r.w_ca3_attractors.detach().cpu()),'sparse':sha(r.w_ca3_sdr.detach().cpu()),'clock':int(c.chemistry.tick)}
failures={}
def device_rows(dev):
 rows=[]
 before=weights();pin=digest(c)
 with ExternalEvaluationBackupCache() as cache:
  for case in evaluation_cases:
   t=time.perf_counter()
   try:
    r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
    if dev.startswith('cuda'):torch.cuda.synchronize()
    emit({'stage':'free','device':dev,'case':case.key,'row':r,'wall_s':time.perf_counter()-t})
    rows.append(r)
   except Exception as e:
    failures[dev]={'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()}
    emit({'stage':'failure','device':dev,'case':case.key,'exception':type(e).__name__,'error':str(e)[:800],'traceback':traceback.format_exc(limit=32),'weights_same':weights()==before,'owner_exact':digest(c)==pin})
    # Native uninstrumented generation confirmation if owner restored.
    if weights()==before and digest(c)==pin:
     try:
      with c.evaluation_context():generate(case.prompt,max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
      emit({'stage':'uninstrumented_retry','device':dev,'case':case.key,'passed':True})
     except Exception as exc:emit({'stage':'uninstrumented_retry','device':dev,'case':case.key,'passed':False,'exception':type(exc).__name__,'error':str(exc)[:800],'traceback':traceback.format_exc(limit=32)})
    break
 assert weights()==before and digest(c)==pin
 emit({'stage':'panel','device':dev,'n':len(rows),'exact':sum(z['exact_eos']for z in rows),'available':sum(bool(z['full_rank'][0]['eventful'])for z in rows),'owner_exact':True})
 return rows
def patch_ca3_device():
 import inspect,textwrap
 from ziwago.cognition.language.parts import readout_math as rm
 src=textwrap.dedent(inspect.getsource(rm.ReadoutMath.clean_up_stimulus_in_ca3_attractor))
 old='sdr_drive = (row_weighted @ q_weighted) / row_l2'
 new='sdr_drive = ((row_weighted @ q_weighted) / row_l2).to(cos_sim)'
 assert src.count(old)==1
 ns=dict(vars(rm));exec(src.replace(old,new),ns)
 fn=ns['clean_up_stimulus_in_ca3_attractor']
 if isinstance(fn,staticmethod):fn=fn.__func__
 rm.ReadoutMath.clean_up_stimulus_in_ca3_attractor=staticmethod(fn)
 emit({'stage':'patch','name':'transient_sdr_drive_to_cos_device','old':old,'new':new})
def patch_phase_cpu():
 import inspect,textwrap
 from ziwago.cognition.language import query_preparation as qp
 src=textwrap.dedent(inspect.getsource(qp.phase_innovations))
 old='center, rms = phase["center"].numpy(), phase["rms"].numpy()'
 new='center, rms = phase["center"].detach().cpu().numpy(), phase["rms"].detach().cpu().numpy()'
 assert src.count(old)==1
 ns=dict(vars(qp));exec(src.replace(old,new),ns)
 qp.phase_innovations=ns['phase_innovations']
 emit({'stage':'patch','name':'phase_numpy_cpu','old':old,'new':new})
def patch_router():
 import inspect,textwrap
 from ziwago.cortex.next16_core import CorticalColumnarSubBankRouter as Router
 original=Router.route_pole_to_sub_bank
 src=textwrap.dedent(inspect.getsource(original))
 old='torch.dot(pole, d["pole"])'
 new='torch.dot(pole, d["pole"].to(pole))'
 assert src.count(old)==1
 ns=dict(original.__globals__);exec(src.replace(old,new),ns)
 Router.route_pole_to_sub_bank=ns['route_pole_to_sub_bank']
 emit({'stage':'patch','name':'transient_router_pole_to_cpu_contract','old':old,'new':new})
 return original
def salience_boundary_after_wave1():
 import inspect,textwrap
 from ziwago.cognition.language.parts import banks
 ro=c.dendritic_plateau_readout
 names=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
 devices={k:str(getattr(ro,k).device)for k in names}
 old={k:sha(getattr(ro,k).detach().cpu())for k in names}
 emit({'stage':'post_imprint_devices','devices':devices,'hashes':old})
 if ro.w_ca3_salience.device==ro.w_ca3_attractors.device:
  emit({'stage':'salience_boundary','applied':False,'reason':'devices_match'})
  return
 assert ro.w_ca3_salience.device.type=='cpu'and ro.w_ca3_attractors.device.type=='cuda'
 # Next acquisition can append new salience rows; keep allocation colocated
 # with actual dense query. Existing measured salience migrated unchanged.
 source=textwrap.dedent(inspect.getsource(banks.ReadoutBanks._imprint_ca3_pole))
 old_line='torch.tensor([float(f_mod)], dtype=torch.float32)'
 new_line='torch.tensor([float(f_mod)], dtype=torch.float32, device=query.device)'
 assert source.count(old_line)==2
 ns=dict(vars(banks));exec(source.replace(old_line,new_line),ns)
 fn=ns['_imprint_ca3_pole'];fn=fn.__func__ if isinstance(fn,staticmethod)else fn
 banks.ReadoutBanks._imprint_ca3_pole=staticmethod(fn)
 ro.w_ca3_salience=ro.w_ca3_salience.to(ro.w_ca3_attractors.device)
 after={k:sha(getattr(ro,k).detach().cpu())for k in names}
 assert old==after
 emit({'stage':'salience_boundary','applied':True,'devices_after':{k:str(getattr(ro,k).device)for k in names},'exact_hashes':old==after,'old':old_line,'new':new_line})
# Observe actual projector arithmetic and the owning native token-learning call.
import ziwago.cortex.spiking_language as sl
l=c.spiking_language_loop;old_update=sl._update_projector;old_learn=l.learn
current={'i':0,'wave':0,'target':None};projector_calls=[]
# Record/replay actual random primitive values for first two native learn ordinals only.
# GPU originals still execute before substituting CPU tensors, so ordinary generator advancement is not skipped.
# Strict signature includes callsite, shape/dtype, scalar parameters and distribution input hashes.
# Intentional matched-noise intervention, not unchanged production computation.
drawfile=Path('/tmp/stage71-cpu-draws.pt');draws=[];draw_index=0;draw_active=False;orig_random={}
if a.draw_mode=='replay':draws=torch.load(drawfile,map_location='cpu',weights_only=True)
random_names=('randn','randn_like','rand','rand_like','randint','randperm','bernoulli','poisson','multinomial','normal')
def make_draw(name,fn):
 @functools.wraps(fn)
 def observed(*args,**kw):
  global draw_index
  if not draw_active or (current['i']>=2 and current['target'] is None):return fn(*args,**kw)
  frame=sys._getframe(1);caller=frame.f_globals.get('__name__','')+':'+frame.f_code.co_name
  # Distribution-dependent probability/rate/mean parameters are authenticated; like-reference is shape-only.
  dep=[]
  if name in ('bernoulli','poisson','multinomial','normal'):
   dep=[sha(v.detach().cpu())for v in args if isinstance(v,torch.Tensor)] + [sha(v.detach().cpu())for k,v in sorted(kw.items())if k in ('input','mean','std')and isinstance(v,torch.Tensor)]
  scalars=[v for v in args if type(v)in (int,float,bool)];scalars_kw={k:v for k,v in kw.items()if k in ('low','high','num_samples','replacement','mean','std')and type(v)in (int,float,bool)}
  out=fn(*args,**kw)
  if not isinstance(out,torch.Tensor):return out
  signature={'primitive':name,'caller':caller,'shape':list(out.shape),'dtype':str(out.dtype),'distribution_inputs':dep,'scalars':scalars,'scalar_keywords':scalars_kw}
  draw_index+=1;raw=sha(out.detach().cpu());expected=None;qualified=True
  if a.draw_mode=='capture':draws.append({'signature':signature,'value':out.detach().cpu().clone()})
  elif a.draw_mode=='replay':
   if draw_index>len(draws)or signature!=draws[draw_index-1]['signature']:
    emit({'stage':'draw_mismatch','ordinal':draw_index,'actual_signature':signature,'expected_signature':draws[draw_index-1]['signature']if draw_index<=len(draws)else None});raise RuntimeError('strict matched draw signature mismatch')
   val=draws[draw_index-1]['value'];expected=sha(val)
   with torch.no_grad():out.copy_(val.to(out))
  delivered=sha(out.detach().cpu());assert expected is None or delivered==expected
  emit({'stage':'draw','draw_i':draw_index,'learn_i_before':current['i'],'signature':signature,'original_draw_sha':raw,'delivered_draw_sha':delivered,'expected_cpu_sha':expected})
  return out
 return observed
for name in random_names:
 fn=getattr(torch,name);orig_random[name]=fn;setattr(torch,name,make_draw(name,fn))

@functools.wraps(old_update)
def observed_projector(w,f,e,gain,*args,**kw):
 assert current['target'] is not None
 fc=f.detach().cpu();ec=e.detach().cpu();col=l.token_to_col[current['target']]
 before=sha(w.detach().cpu());r=old_update(w,f,e,gain,*args,**kw);after=sha(w.detach().cpu())
 receipt={'stage':'projector','learn_i':current['i'],'wave':current['wave'],'target':current['target'],'W_before':before,'W_after':after,'feature_sha':sha(fc),'feature':fc.flatten().tolist()if current['i']<=4 else None,'feature_norm':float(fc.norm()),'feature_count':int(fc.numel()),'error_sha':sha(ec),'error_target':float(ec[col]),'error_norm':float(ec.norm()),'gain':float(gain),'optimizer':kw.get('optimizer','sgd'),'actual_norms':[float(x)for x in r]}
 projector_calls.append(current['i']);emit(receipt);return r
sl._update_projector=observed_projector
@functools.wraps(old_learn)
def observed_learn(out,target,*args,**kw):
 current['i']+=1;current['target']=int(target)
 tf=[{'tick':int(f.tick_id),'spikes':int(f.spikes_by_zone.count_nonzero()),'spikes_sha':sha(f.spikes_by_zone.detach().cpu()),'mesh_sha':sha(f.mesh_final_source.detach().cpu())if isinstance(f.mesh_final_source,torch.Tensor)else None}for f in out.zone_event_frames]
 result=old_learn(out,target,*args,**kw)
 emit({'stage':'learn','learn_i':current['i'],'wave':current['wave'],'target':int(target),'frames':tf,'actual_projector':current['i']in projector_calls,'updated':bool(result.get('updated')),'predicted_before_update':result.get('predicted_before_update'),'loss':result.get('loss'),'readout_update_norm':result.get('readout_update_norm'),'readout_applied_delta_norm':result.get('readout_applied_delta_norm'),'skip_reason':result.get('skip_reason'),'clock':int(c.chemistry.tick)})
 current['target']=None;return result
l.learn=observed_learn
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'cuda':torch.cuda.get_device_name(0)if a.gpu else None,'seed':seed,'cases':[dataclasses.asdict(x)for x in cases],'geometry':actual_geometry})
 before=weights()
 if a.gpu:patch_ca3_device();patch_phase_cpu();patch_router();c.to('cuda');torch.cuda.synchronize()
 after=weights();emit({'stage':'initial_move','before':before,'after':after,'exact_weights':before==after,'pyr_device':str(c.moe_cortex.columns[0].pyr.v_s.device)})
 assert before==after
 train=[x for x in cases if x.split=='train'];completed=0
 draw_active=True
 for wave in range(1,2):
  current['wave']=wave;order=[]
  for repetition in range(3):
   for j in range(2):
    pair=train[2*j:2*j+2];reverse=((wave-1)*3+repetition+j)%2==1;order.extend(pair[::-1]if reverse else pair)
  pairs=[TokenizedDialogPair('ask_to_test_ca3_source',c.encode_text(x.prompt),[x.target],1.,split='train')for x in order]
  start=int(c.chemistry.tick);before=weights();c.life.cfg.language_full_window=True;t=time.perf_counter()
  try:
   r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='paired',mesh_recovery_extra_windows=0)
   if a.gpu:torch.cuda.synchronize()
  except Exception as e:
   emit({'stage':'train_failure','wave':wave,'error':str(e)[:800],'exception':type(e).__name__,'traceback':traceback.format_exc(limit=40),'physical_ticks_completed':int(c.chemistry.tick)-start,'before':before,'after':weights()});break
  finally:c.life.cfg.language_full_window=False
  completed+=1;emit({'stage':'train','wave':wave,'schedule':[x.key for x in order],'ticks':int(c.chemistry.tick)-start,'weights':weights(),'updates':r.get('spiking_token_updates'),'wall_s':time.perf_counter()-t})
  if wave==1 and a.gpu:salience_boundary_after_wave1()
 draw_active=False
 if a.draw_mode=='capture':torch.save(draws,drawfile)
 if a.draw_mode=='replay':emit({'stage':'draw_terminal','captured':len(draws),'consumed':draw_index,'equal_count':len(draws)==draw_index})
 emit({'stage':'summary','completed_waves':completed,'learn_calls':current['i'],'projector_calls':len(projector_calls),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.gpu else None})
finally:
 for name,fn in orig_random.items():setattr(torch,name,fn)
 sl._update_projector=old_update;c.close()
