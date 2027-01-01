"""Read-only independent source negative forms: no target/authority label."""
import functools,hashlib,random
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from .margin_observer import digest
NEG=(
 'Which colour was registered for the lamp designated velnix?',
 'State the remembered hue of the lamp named draneth.',
 'What colour belongs to the quartz or obsidian lamp?',
 'Which recorded lamp colour applies here without an identifier?',
 'If the cobalt lamp were newly measured through polarized light, what hue would it have?',
 'Give the unknown colour of the quartz lamp if a future measurement changes it.',
)
def test_negative(core,torch):
 cls=type(core);owner=core.spiking_language_loop;lcls=type(owner);ctx0=cls.evaluation_context;w0=cls._present_language_window;p0=lcls.predict
 cache=ExternalEvaluationBackupCache();trace=[];scores=[];rows=[]
 def pin():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 def rngpin():
  n=np.random.get_state();return (hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),digest(torch.random.get_rng_state()),hashlib.sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
 @functools.wraps(ctx0)
 def ctx(self,*args,**kw):
  if self is core:kw['external_backup_cache']=cache;kw['strict_content']=True
  return ctx0(self,*args,**kw)
 @functools.wraps(w0)
 def window(self,x,*args,**kw):
  out=w0(self,x,*args,**kw)
  if self is core:
   ff=tuple(out.zone_event_frames);trace.append(dict(input_sha=digest(x),physical_frames=len(ff),actual_zonal_event=any(bool((f.mesh_final_source>=0).any())for f in ff if isinstance(f.mesh_final_source,torch.Tensor))))
  return out
 @functools.wraps(p0)
 def pred(self,*args,**kw):
  z=p0(self,*args,**kw)
  if self is owner:scores.append(dict(scores_sha=digest(z),count=int(z.numel()),event=bool(owner.last_spike_nonzero),winner=int(z.argmax())))
  return z
 before=pin();rp=rngpin();cls.evaluation_context=ctx;cls._present_language_window=window;lcls.predict=pred
 try:
  for prompt in NEG:
   assert pin()==before and rngpin()==rp
   trace.clear();scores.clear();t=int(core.chemistry.tick)
   with core.evaluation_context():
    r=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False)
    ticks=int(core.chemistry.tick)-t
   assert pin()==before and rngpin()==rp and all(s['count']==50257 for s in scores)
   ids=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));rows.append(dict(source=hashlib.sha256(prompt.encode()).hexdigest(),actual=ids,natural_eos=eos,abstain_with_eos=not ids and eos,spontaneous_token=bool(ids),finish=r.get('generation_finish_reason'),physical_ticks=ticks,window_trace=list(trace),score_trace=list(scores),source_authority=False,execution_permitted=False))
 finally:cls.evaluation_context=ctx0;cls._present_language_window=w0;lcls.predict=p0;cache.close()
 return rows
