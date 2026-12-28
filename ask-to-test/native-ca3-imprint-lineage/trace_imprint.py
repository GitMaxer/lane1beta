"""Passive training lineage observer over the exact previous native_ca3 protocol."""
import sys,runpy,functools,json,inspect
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout as Readout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256 as sha
# The underlying runner owns seed, training/free policy, targets, exact restoration.
prog=Path(sys.argv.pop(1)); trace=Path(sys.argv.pop(1))
active={'wave':None,'pair_indices':[]}
f=trace.open('x')
def emit(kind,**row):
 print(json.dumps({'stage':kind,'wave':active['wave'],**row},allow_nan=False),file=f,flush=True)
def vec(t):return {'sha':sha(t),'values':t.detach().cpu().tolist()}
def sd(t):return {'sha':sha(t),'active':t.nonzero().flatten().tolist()}
def snapshot(ro):
 return {'count':int(ro.w_ca3_attractors.shape[0]),'dense_sha':sha(ro.w_ca3_attractors),'sdr_sha':sha(ro.w_ca3_sdr),'salience_sha':sha(ro.w_ca3_salience),'trace_sha':sha((ro.w_episode_trace,ro.w_episode_trace_len))}
def caller_pair(fr):
 return int(fr.f_locals['pair_index']) if 'pair_index' in fr.f_locals else None
orig_train=Flat.train_wave_with_neuromodulator_reward
@functools.wraps(orig_train)
def train(self,pairs,wave_idx=1,*args,**kw):
 assert active['wave'] is None
 active.update(wave=int(wave_idx),pair_indices=[])
 emit('wave_start',pairs=[{'stimulus_ids':list(p.stimulus_ids),'response_ids':list(p.response_ids)} for p in pairs],bank=snapshot(self.dendritic_plateau_readout),clock=int(self.chemistry.tick))
 try:
  result=orig_train(self,pairs,wave_idx,*args,**kw)
  emit('wave_end',bank=snapshot(self.dendritic_plateau_readout),clock=int(self.chemistry.tick),pair_statuses=[{'index':i,'pair_id':x.get('pair_id'),'status':x.get('training_status'),'trace_status':x.get('episode_trace_status'),'module_updates':x.get('module_updates')} for i,x in enumerate(result.get('pair_training_statuses',[]))])
  return result
 finally:active.update(wave=None,pair_indices=[])
orig_prep=Flat._prepare_language_query
@functools.wraps(orig_prep)
def prep(self,prompt,q_raw,*args,**kw):
 fr=sys._getframe(1); ix=caller_pair(fr)
 if active['wave'] is None or ix is None:return orig_prep(self,prompt,q_raw,*args,**kw)
 active['preparing_pair']=ix
 try:ret=orig_prep(self,prompt,q_raw,*args,**kw)
 finally:active.pop('preparing_pair',None)
 q,poles,_=ret
 emit('train_prepare',pair_index=ix,prompt=prompt,raw=vec(q_raw),chosen=vec(q),poles=[vec(p)for p in poles],selected_ids=list(self.last_selected_ca3_pole_indices),resonances=list(self.last_selected_ca3_pole_resonances),bank=snapshot(self.dendritic_plateau_readout))
 return ret
orig_clean=Readout.clean_up_stimulus_in_ca3_attractor
@functools.wraps(orig_clean)
def clean(self,q,*args,**kw):
 fr=sys._getframe(1);loc=fr.f_locals
 if active['wave'] is None or active.get('preparing_pair') is None or fr.f_code.co_name!='compute_clause_attractor_poles':return orig_clean(self,q,*args,**kw)
 line=fr.f_lineno
 path='fallback' if 'c_ids' in loc and line>=5574 else ('subclause' if line>=5540 else 'primary')
 source=list(loc['c_ids'] if path=='fallback' else loc['sub_ids'] if path=='subclause' else loc['content_ids'])
 all_ids=list(loc['u_ids'] if path=='fallback' else loc.get('cl_ids',[]))
 sdr=kw.get('q_sdr2048')
 result=orig_clean(self,q,*args,**kw);v,info=result
 emit('train_cleanup',pair_index=active['preparing_pair'],path=path,line=line,source_ids=source,all_ids=all_ids,query=vec(q),sdr=sd(sdr),result=vec(v),top_id=int(self.last_top_pole_idx),scores=[float(x[0]) for x in info])
 return result
orig_batch=Readout.imprint_response_batch_vectorized
@functools.wraps(orig_batch)
def batch(self,batch_items,*args,**kw):
 if active['wave'] is None:return orig_batch(self,batch_items,*args,**kw)
 fr=sys._getframe(1); mapping=list(fr.f_locals.get('dend_batch_pair_indices',[])); assert len(mapping)==len(batch_items)
 active['pair_indices']=mapping
 memory=kw.get('memory_query_vecs')
 emit('batch',mapping=mapping,items=[{'pair_index':mapping[i],'q':vec(x[0]),'memory_query':vec(memory[i]) if memory is not None else None,'response_ids':list(x[2]),'stimulus_content_ids':list(x[4]),'response_content_ids':list(x[5])}for i,x in enumerate(batch_items)])
 return orig_batch(self,batch_items,*args,**kw)
orig_imprint=ReadoutBanks._imprint_ca3_pole
@functools.wraps(orig_imprint)
def imprint(ro,query,stimulus_ids,response_content_ids,f_mod):
 if active['wave'] is None:return orig_imprint(ro,query,stimulus_ids,response_content_ids,f_mod)
 fr=sys._getframe(1); item_idx=fr.f_locals.get('item_idx'); mapping=active['pair_indices']; pair=mapping[item_idx] if type(item_idx) is int and item_idx<len(mapping) else None
 before=snapshot(ro); sims=(ro.w_ca3_attractors@query).detach().cpu().tolist()
 result=orig_imprint(ro,query,stimulus_ids,response_content_ids,f_mod)
 after=snapshot(ro)
 emit('imprint',item_idx=item_idx,pair_index=pair,query=vec(query),stimulus_content_ids=list(stimulus_ids),response_content_ids=list(response_content_ids),prewrite_cosines=sims,returned_pole=int(result),before=before,after=after,action='create' if after['count']>before['count'] else 'merge_or_capacity',stored_dense=vec(ro.w_ca3_attractors[result]),stored_sdr=sd(ro.w_ca3_sdr[result]))
 return result
orig_register=Readout.register_episode_trace
@functools.wraps(orig_register)
def register(self,pole_idx,token_ids):
 if active['wave'] is None:return orig_register(self,pole_idx,token_ids)
 fr=sys._getframe(1);ii=fr.f_locals.get('item_idx');mapping=active['pair_indices'];pair=mapping[ii] if type(ii) is int and ii<len(mapping) else None
 before=self.episode_trace_status(pole_idx);prev=self.episode_trace(pole_idx)
 status=orig_register(self,pole_idx,token_ids)
 emit('trace_register',pair_index=pair,item_idx=ii,pole=int(pole_idx),incoming=list(token_ids),before_status=before,before_trace=prev,returned=status,after_status=self.episode_trace_status(pole_idx),after_trace=self.episode_trace(pole_idx))
 return status
Flat.train_wave_with_neuromodulator_reward=train
Flat._prepare_language_query=prep
Readout.clean_up_stimulus_in_ca3_attractor=clean
Readout.imprint_response_batch_vectorized=batch
ReadoutBanks._imprint_ca3_pole=staticmethod(imprint)
Readout.register_episode_trace=register
try:runpy.run_path(str(prog),run_name='__main__')
finally:
 f.close()
 Flat.train_wave_with_neuromodulator_reward=orig_train
 Flat._prepare_language_query=orig_prep
 Readout.clean_up_stimulus_in_ca3_attractor=orig_clean
 Readout.imprint_response_batch_vectorized=orig_batch
 ReadoutBanks._imprint_ca3_pole=staticmethod(orig_imprint)
 Readout.register_episode_trace=orig_register
