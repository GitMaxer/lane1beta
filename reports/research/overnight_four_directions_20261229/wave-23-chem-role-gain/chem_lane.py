"""Actual simulated ACh pulse and independent measured sensory-role cue gain, before motor input."""
import inspect,textwrap,types
import torch
from source_lane import Lane
from lane_run import query_one,same_source
from probe import clock

class ChemicalLane(Lane):
 def __init__(self,c,cue_mode,pulse):
  assert cue_mode in ('none','fixed','adaptive') and pulse in ('natural','ach_low','ach_high')
  super().__init__(c,'off' if cue_mode=='none' else 'factor',gain=.36)
  self.cue_mode=cue_mode;self.pulse=pulse;self.pulses=[];self.receivers=[]
 def mix(self,core,q,prefix,pos,base,apical):
  b=core.life.modulator_bundle(core);ach=float(b['ach']);scalar=float(core.chemistry.s.ach)
  assert 0<=ach<=1 and 0<=scalar<=1
  self.gain=0. if self.cue_mode=='none' else .36 if self.cue_mode=='fixed' else .5*ach
  out=super().mix(core,q,prefix,pos,base,apical)
  if self.ready:self.records[-1].update(cue_mode=self.cue_mode,pulse=self.pulse,actual_ach=ach,scalar_ach=scalar,actual_ne=float(b['ne']),actual_da=float(b['da']),actual_da_phasic=float(b['da_phasic']),measured_gain=self.gain)
  return out
 def install(self):
  old=super().install();mixed=self.c._language_token_components
  def apply(core,q,prefix,pos,*args,**kw):
   if self.ready:
    old_ach=float(core.chemistry.s.ach);requested=old_ach if self.pulse=='natural' else .125 if self.pulse=='ach_low' else .875
    if self.pulse!='natural':core.chemistry.s.ach=requested
    self.pulses.append(dict(tick=clock(core),prefix=list(prefix),position=pos,old_ach=old_ach,actual_ach=float(core.chemistry.s.ach),requested=requested,pulse=self.pulse))
   return mixed(q,prefix,pos,*args,**kw)
  self.c._language_token_components=types.MethodType(apply,self.c);return old
 def monitor(self):
  c=self.c;old=c.moe_cortex.step
  def observed(*args,**kw):
   cx=kw.get('organism_context')
   if isinstance(cx,dict) and 'ach' in cx:self.receivers.append(dict(tick=int(c.chemistry.tick),pre_cortex_clock=int(c.moe_cortex.global_clock_tick),ach=float(cx['ach']),ne=float(cx['ne']),da=float(cx['da']),da_phasic=float(cx['da_phasic'])))
   return old(*args,**kw)
  c.moe_cortex.step=observed;return old

def chemical_query(*args,pulse='natural',**kw):
 f=query_one;s=textwrap.dedent(inspect.getsource(f));a='lane=Lane(c,mode);old=lane.install();admit=idx.admit';assert s.count(a)==1
 s=s.replace(a,'lane=ChemicalLane(c,mode,wave23_pulse);old=lane.install();old_moe=lane.monitor();admit=idx.admit')
 a='finally:idx.admit=admit;c._language_token_components=old';assert s.count(a)==1;s=s.replace(a,'finally:idx.admit=admit;c._language_token_components=old;c.moe_cortex.step=old_moe')
 a='lane_observations=lane.observations,lane_physical=lane.records)';assert s.count(a)==1;s=s.replace(a,'lane_observations=lane.observations,lane_physical=lane.records,chem_pulses=lane.pulses,actual_cortical_receiver=lane.receivers,pulse=wave23_pulse)')
 ns=dict(f.__globals__,ChemicalLane=ChemicalLane,wave23_pulse=pulse);exec(compile(s,'<wave23-actual-chemical-source-cue>','exec'),ns);return ns['query_one'](*args,**kw)
