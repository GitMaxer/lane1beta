"""Actual fixed-W native readout of independently observed entity alias M."""
import argparse,functools,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app import tokenizer
ARMS=('direct','delta','angle')
ALIASES=('Mira','Taro')
TEMPLATES=('Tell me the color assigned to the {} lamp.','The lamp designation is {}. Report the color.','Give the recorded color of the lamp named {}.','What color does the {} lamp have?')
PHASES=('before','acquired','revision','reversal')
def digest(x):return sha256(json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()
def run(core,torch,checkpoint,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 restore();cls=type(core);orig=cls.compute_clause_attractor_poles;dist0=cls._language_token_distribution;op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));w0=data_sha256(core.spiking_language_loop.w_projector)
 tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache)
 # M carries only independently observed entity alias relations, never color/answer label.
 observations={'Mira':('quartz',sha256(b"Observed in the lamp register: Mira designates quartz.").hexdigest()),'Taro':('obsidian',sha256(b"Observed in the lamp register: Taro designates obsidian.").hexdigest())}
 revised={**observations,'Mira':('obsidian',sha256(b"Revised lamp register observation: Mira now designates obsidian.").hexdigest())}
 ms={'before':{},'acquired':observations,'revision':revised,'reversal':observations};mpins={k:digest(v)for k,v in ms.items()};assert mpins['acquired']==mpins['reversal'] and mpins['acquired']!=mpins['revision']
 rows=[];phase='before';active=None;calls=[];readouts=[];ticks=0;rng=np.random.default_rng(317);Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
 def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 def h(x):return sha256(arr(x).astype('<f4').tobytes()).hexdigest()
 @functools.wraps(orig)
 def poles(self,user_utterance,*args,**kw):
  q0=orig(self,user_utterance,*args,**kw)
  if self is not core or active is None or active['scope']!='lamp-record' or active['alias'] not in ms[phase]:return q0
  alias=active['alias'];canonical,receipt=ms[phase][alias];source=make_plan(user_utterance,tokpin,split,enc,core.encode_text(user_utterance),core.CONTENT_STOP);assert source.input_digest==active['sha']
  matches=[s for s in source.spans if s.raw.decode().strip()==alias];assert len(matches)==1;sp=matches[0];raw=sp.raw.decode();left=raw[:len(raw)-len(raw.lstrip())];right=raw[len(raw.rstrip()):];sensory=(source.canonical[:sp.begin]+(left+canonical+right).encode()+source.canonical[sp.end:]).decode().strip();proof=make_plan(sensory,tokpin,split,enc,core.encode_text(sensory),core.CONTENT_STOP)
  qc=orig(self,sensory,*args,**kw)
  if len(q0)!=1 or len(qc)!=1:
   calls.append(dict(source=source.input_digest,phase=phase,status='multi_pole_unmodified'));return q0
  a=torch.nn.functional.normalize(q0[0],dim=0);b=torch.nn.functional.normalize(qc[0],dim=0);co=float((a@b).clamp(-1,1))
  if arm=='direct':out=b
  elif arm=='delta':out=torch.nn.functional.normalize(.5*a+.5*b,dim=0)
  else:
   v=arr(a).astype(float);z=Q@arr(b).astype(float);z=z-v*(v@z);z/=max(np.linalg.norm(z),1e-12);out=torch.as_tensor(co*v+np.sqrt(max(0.,1-co*co))*z,dtype=a.dtype,device=a.device);out=torch.nn.functional.normalize(out,dim=0)
  calls.append(dict(source=source.input_digest,phase=phase,status='observed_alias_access',memory=mpins[phase],alias_evidence=receipt,exact_span=[sp.begin,sp.end],sensory_plan=proof.digest,raw=h(a),canonical=h(b),transmitted=h(out),cos_raw_canonical=co,cos_raw_transmitted=float((a@out).clamp(-1,1))))
  return [out]
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  ret=dist0(self,q,prefix,pos,*args,**kw)
  if self is core and active is not None:
   ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257
   readouts.append(dict(source=active['sha'],pos=int(pos),query=h(q),logits=h(logits),raster=[h(f.spikes_by_zone)for f in tuple(out.zone_event_frames)],final_source=[h(f.mesh_final_source)for f in tuple(out.zone_event_frames)],event=bool(core.spiking_language_loop.last_spike_nonzero)))
  return ret
 cls.compute_clause_attractor_poles=poles;cls._language_token_distribution=dist
 try:
  for phase in PHASES:
   # Observations assign entity identity; evaluation labels below are separately authored expected known old facts.
   pair=[(t.format(a),a,'lamp-record',('black' if phase=='revision' else 'white')if a=='Mira' else 'black','alias')for a in ALIASES for t in TEMPLATES]
   pair += [(p,None,'canonical',t,'old')for p,t in OLD+OLD_HELD]
   pair += [('Tell me the color assigned to the Lira lamp.','Lira','lamp-record',None,'unknown'),('In a fictional register, what color is the Mira lamp?','Mira','fictional',None,'out_of_scope')]
   for text,alias,scope,expected,group in pair:
    restore();active=dict(sha=sha256(text.encode()).hexdigest(),alias=alias,scope=scope);start=len(calls);rstart=len(readouts);starttick=int(core.chemistry.tick)
    with core.evaluation_context():out=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-starttick
    actual=out.get('selected_surface_token_ids',[]);eos=bool(out.get('stopped_by_learned_eos'));exp=core.encode_text(expected)if expected else None;rows.append(dict(phase=phase,group=group,alias=alias,source=active['sha'],expected=exp,actual=actual,eos=eos,correct=actual==exp and eos if exp is not None else False,finish=out.get('generation_finish_reason'),calls=calls[start:],readouts=readouts[rstart:],fact_authority=False if group in ('unknown','out_of_scope') else None));active=None
    print(arm,phase,group,alias,actual,eos,flush=True)
 finally:active=None;cls.compute_clause_attractor_poles=orig;cls._language_token_distribution=dist0;restore()
 assert data_sha256(core.spiking_language_loop.w_projector)==w0 and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op
 phases={p:[r for r in rows if r['phase']==p]for p in PHASES}
 def key(r):return digest([r['actual'],r['eos'],r['readouts']])
 protected=[r for r in phases['acquired']if r['group']=='old' or r['alias']=='Taro'];revision={r['source']:r for r in phases['revision']};reversal={r['source']:r for r in phases['reversal']}
 flips=[r for r in phases['acquired']if r['alias']=='Mira' and r['group']=='alias' and r['correct'] and revision[r['source']]['correct'] and reversal[r['source']]['correct'] and r['actual']!=revision[r['source']]['actual'] and r['actual']==reversal[r['source']]['actual']]
 return dict(pin=pin,arm=arm,physical_ticks=ticks,memory=mpins,frozen_w=w0,phases={p:{g:sum(r['correct']for r in p0 if r['group']==g)for g in ('alias','old')}for p,p0 in phases.items()},alias_scores={p:{a:sum(r['correct']for r in p0 if r['group']=='alias' and r['alias']==a)for a in ALIASES}for p,p0 in phases.items()},flips=len(flips),protected_exact=sum(key(r)==key(revision[r['source']])==key(reversal[r['source']])for r in protected),protected_count=len(protected),unsupported_emissions=sum(bool(r['actual'])for r in rows if r['group']in ('unknown','out_of_scope')),rows=rows)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.arm);a.out.write_text(json.dumps(dict(scope='P317_alias_m_native_readout',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
