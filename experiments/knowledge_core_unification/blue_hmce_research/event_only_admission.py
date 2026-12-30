"""G13b strict observed-source event memory admission; actual native writer, no output label.
This component never initializes a Flat owner. `observe_event` only on assigned native owner.
"""
from __future__ import annotations
import contextlib,base64,json
from dataclasses import dataclass
import numpy as np
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import protected,subseq,tensor,digest,hook
from ziwago.cognition.language.parts.banks import ReadoutBanks
F_MOD=1.0
MEMORY_FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
LANGUAGE_FIELDS=('w_dend_out','w_core_dend_out','w_swr_dend_out','w_episode_trace','w_episode_trace_len')

def inventory(packet):
 roots=[r for r in packet['rows']if r['bits']==[0,0,0]];require(len(roots)==6,'exact R10 canonical observed source families');out=[]
 for r in sorted(roots,key=lambda x:x['group']):
  for i,e in enumerate(r['events']):
   raw=e['span']['literal'];key=canonical(r['ordered_events'][i]);out.append(dict(source='event-'+sha(raw.encode())[:32],raw=raw,raw_sha=sha(raw.encode()),event_key=key,group=r['group'],split=r['split'],position=i,parent_source=r['source_id'],source_event=e,standalone_bpe=e['standalone_expected_bpe']))
 require(len(out)==12 and len({r['raw_sha']for r in out})==12 and len({r['event_key']for r in out})==12,'exact12 canonical event source observations');return out

def decode64(r):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.float32);require(r['dtype']=='float32'and r['shape']==[64]and a.size==64 and sha(b)==r['sha256']and np.isfinite(a).all(),'exact native q64 receipt');return torch.from_numpy(a.copy())

def decode_tensor(r):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);require(sha(b)==r['sha256']and np.isfinite(a).all(),'exact native tensor receipt');return torch.from_numpy(a.copy())

@dataclass(frozen=True)
class EventObservation:
 source:dict
 actual_q:torch.Tensor
 actual_retained:tuple
 actual_receipt:dict
 protected_receipt:dict
 receipt_pin:str
 source_pin:str
 @property
 def receipt_sha(self):return self.receipt_pin

 def validate_current(self):
  require(sha(canonical(self.source).encode())==self.source_pin and sha(canonical(self.actual_receipt).encode())==self.receipt_pin and sha(self.source['raw'].encode())==self.source['raw_sha']and digest(self.actual_q)==self.actual_receipt['actual_q_sha'] and self.actual_retained==tuple(self.actual_receipt['actual_retained_ids']) and protected(self.source['source_event'],list(self.actual_retained))==self.protected_receipt,'source observation bytes unchanged')


def qualify_event(source,actual_ids,canonical_raw,events,start_tick,end_tick,owner_before,owner_after,W_before,W_after):
 """Strict actual cap join. No candidate inferred from vector proximity or raw BPE alone."""
 try:
  require(owner_before==owner_after and W_before==W_after,'exact read-only owner/W restoration');require(source['raw']==canonical_raw and sha(source['raw'].encode())==source['raw_sha'] and list(actual_ids)==source['standalone_bpe']['ids'],'exact observed event source BPE/canonical')
  raw=[x for x in events if x['stage']=='raw_query'];selected=[x for x in events if x['stage']=='selected_query'];prep=[x for x in events if x['stage']=='preparation'];require(len(raw)==len(selected)==len(prep)==1 and raw[0]['prompt']==source['raw'],'actual one source prep')
  sel=selected[0];pp=prep[0];require(len(sel['poles'])==len(pp['poles'])==1 and sel['q']['sha256']==pp['q']['sha256']==sel['poles'][0]['sha256']==pp['poles'][0]['sha256'],'single actual source event pole');q=decode64(pp['q']);require(abs(float(q.norm())-1)<2e-6,'unit actual selected physical q')
  phys=[r for r in events if r['stage']=='physical'];require(len(phys)==2 and end_tick-start_tick==2 and [r['tick']for r in phys]==[start_tick+1,start_tick+2]and all(r['prep']and r['position']is None for r in phys),'actual two preparation steps, no decoder')
  require(torch.equal(q,decode64(phys[0]['input']))and torch.equal(torch.nn.functional.normalize(torch.roll(q,shifts=1,dims=-1),p=2,dim=-1),decode64(phys[1]['input'])),'actual event q and rolled motor')
  require(all('mesh'in x and 'router'in x and 'spikes'in x for x in phys),'actual physical frames evidence')
  for f in phys:
   for name in ('input','mesh','router','spikes','weights','winner','final'):
    if isinstance(f.get(name),dict)and'b64'in f[name]:decode_tensor(f[name])
  cleanup=[r for r in events if r['stage']=='ca3_cleanup'and r['pole']['sha256']==pp['q']['sha256']and not r['candidates']and r['no_match']]
  require(cleanup,'actual pristine no-match source sensory q')
  witness=[]
  for cl in cleanup:
   actual_q=decode64(cl['q']);pole=decode64(cl['pole']);require(torch.equal(torch.nn.functional.normalize(actual_q,p=2,dim=0),pole),'actual native no-match normalized q');decode_tensor(cl['sdr'])
   for st in events:
    if st['stage']=='stimulus_vector'and st['vector']['sha256']==cl['q']['sha256'] and subseq(list(actual_ids),st['ids']):witness.append(tuple(st['ids']))
  require(len(set(witness))==1,'unique observed retained occurrence list for actual physical q');retained=tuple(witness[0]);pr=protected(source['source_event'],list(retained));require(pr['fields']['label']['complete'],'actual observed event label occurred in physical cue')
  rec=dict(source=source['source'],raw_sha=source['raw_sha'],event_key=source['event_key'],actual_ids=list(actual_ids),actual_retained_ids=list(retained),actual_q_sha=digest(q),actual_q=tensor(q),actual_canonical=canonical_raw,actual_events=events,start_tick=start_tick,end_tick=end_tick,owner_before=owner_before,owner_after=owner_after,W_before=W_before,W_after=W_after,scope='actual source-only sensory event prep, no language output/teacher')
  return EventObservation(source,q.detach().clone(),retained,rec,pr,sha(canonical(rec).encode()),sha(canonical(source).encode()))
 except (RuntimeError,ValueError,TypeError,KeyError,IndexError):return None


def observe_event(core,source,nr,cap,cache):
 """Prospective actual owner read-only observation, never trains or decodes."""
 pin=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);canon=[];raw=source['raw'];binder=core.role_filler_binder;old=binder.rewrite_utterance_to_canonical_for_ca3
 def rewrite(s,*a,**kw):
  z=old(s,*a,**kw);canon.append((s,z));return z
 with core.evaluation_context(external_backup_cache=cache):
  with cap.observe_source(core,'stock')as events,hook(binder,'rewrite_utterance_to_canonical_for_ca3',rewrite):
   ids=list(core.encode_text(raw));q_raw=core.compute_stimulus_vec64(ids);bindings=binder.extract_slot_bindings(raw);q,poles,out=core._prepare_language_query(raw,q_raw,use_ngrams=False,enable_multi_hop=False,role_filler_bindings=bindings,fast=True,hippocampal_learning_override=False,query_preparation_mode='native')
  end=int(core.chemistry.tick)
 owner_after=nr.digest(core);W_after=nr.data_sha256(core.spiking_language_loop.w_projector);require(core.chemistry.tick==tick and owner_after==pin and W_after==W,'actual no-write source observation owner exact restoration')
 if len(canon)!=1 or canon[0][0]!=raw:return None
 return qualify_event(source,ids,canon[0][1],events,tick,end,pin,owner_after,W,W_after)

class EventBankBeforeImage:
 """Restore only actual existing memory writer mutable tensors and original object IDs."""
 def __init__(self,ro):self.ro=ro;self.original={k:getattr(ro,k)for k in MEMORY_FIELDS};self.clones={k:v.detach().clone()for k,v in self.original.items()};self.lang={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS};self.links=canonical(getattr(ro,'w_ca3_episode_links',{}))
 def restore(self):
  with torch.no_grad():
   for k,v in self.original.items():v.copy_(self.clones[k]);setattr(self.ro,k,v)
  require(all(getattr(self.ro,k)is v and torch.equal(v,self.clones[k])for k,v in self.original.items()),'actual CA3 memory before-image exact and original tensor objects');require(all(digest(getattr(self.ro,k))==h for k,h in self.lang.items())and canonical(getattr(self.ro,'w_ca3_episode_links',{}))==self.links,'language weights/trace and episode links untouched')

class EventLedger:
 def __init__(self):self.rows={};self.exposures=[]
 def register(self,row,obs):
  self.rows.setdefault(row,set()).add(obs.source['event_key']);self.exposures.append((obs.source['source'],row,obs.receipt_sha))
 def authority(self,row,key):return self.rows.get(row)=={key}
 def sha(self):return sha(canonical(dict(rows={str(k):sorted(v)for k,v in self.rows.items()},exposures=self.exposures)).encode())


def admit_actual(ro,obs,ledger,emit,step):
 """Actual existing native CA3 writer, source only; not a natural online writer claim."""
 require(isinstance(obs,EventObservation)and ro.learning_enabled,'actual qualified observation and enabled memory writer');obs.validate_current();require(obs.protected_receipt['fields']['label']['complete'],'actual retained label evidence');require(obs.actual_q.shape==(64,)and obs.actual_q.dtype==torch.float32 and abs(float(obs.actual_q.norm())-1)<2e-6,'actual observed unit q')
 before={k:digest(getattr(ro,k))for k in MEMORY_FIELDS};language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS};links=canonical(getattr(ro,'w_ca3_episode_links',{}));old_poles=ro.w_ca3_attractors.detach().clone();old_sdr=ro.w_ca3_sdr.detach().clone();old_sal=ro.w_ca3_salience.detach().clone();old_usage=ro.sdr_column_usage.detach().clone();n=len(old_poles)
 sourceids=list(obs.actual_retained);actual_sdr=torch.clamp(ro._compute_cortical_sdr2048(sourceids,normalize=False)+.95*ro._compute_cortical_sdr2048([],normalize=False),max=1.2);require(float(actual_sdr.norm())>0,'nonempty actual source-only SDR')
 with torch.no_grad():row=ReadoutBanks._imprint_ca3_pole(ro,obs.actual_q.detach().clone(),sourceids,[],F_MOD)
 nn=len(ro.w_ca3_attractors);require(type(row)is int and 0<=row<nn and nn in (n,n+1) and n<4096,'native actual writer returned row/add-merge')
 if nn==n+1:
  require(row==n and torch.equal(ro.w_ca3_attractors[row],obs.actual_q)and torch.equal(ro.w_ca3_sdr[row],actual_sdr)and float(ro.w_ca3_salience[row])==F_MOD and torch.equal(ro.w_ca3_attractors[:n],old_poles),'actual native append no forced row')
 else:
  require(torch.equal(ro.w_ca3_attractors,old_poles)and torch.equal(ro.w_ca3_sdr[row],torch.max(old_sdr[row],actual_sdr))and float(ro.w_ca3_salience[row])==max(float(old_sal[row]),F_MOD),'actual native merge unchanged row vector')
 require(torch.equal(ro.sdr_column_usage,old_usage+(actual_sdr>0).float()*.25)and all(digest(getattr(ro,k))==h for k,h in language.items())and canonical(getattr(ro,'w_ca3_episode_links',{}))==links,'actual source memory only, no response trace/W change')
 ledger.register(row,obs);r=dict(stage='event_admission_write',step=step,source=obs.source['source'],source_sha=obs.source['raw_sha'],event_key=obs.source['event_key'],observation_sha=obs.receipt_sha,response_content_ids=[],stimulus_ids=sourceids,actual_q=tensor(obs.actual_q),actual_source_sdr=tensor(actual_sdr),row=row,n_before=n,n_after=nn,merged=nn==n,actual_pole_after=tensor(ro.w_ca3_attractors[row]),actual_sdr_after=tensor(ro.w_ca3_sdr[row]),f_mod=F_MOD,before=before,after={k:digest(getattr(ro,k))for k in MEMORY_FIELDS},language_unchanged=language,ledger_sha=ledger.sha(),authority=ledger.authority(row,obs.source['event_key']));emit(r);return row

def ledger_route_join(source,scope_records,panel,ledger):
 """Independent post-admission source authority; never choose/force a native row."""
 keys=[canonical(v)for v in source['ordered_events']];expected=[]
 for k in keys:
  rows=[i for i,z in ledger.rows.items()if z=={k}]
  if len(rows)!=1:return dict(qualified=False,reason='missing_or_ambiguous_admitted_event_row',ledger_sha=ledger.sha())
  expected.append(rows[0])
 require(expected[0]!=expected[1],'distinct exact event ledger rows');c=[r for r in scope_records if r['stage']=='chronology_clause_cleanup'and r['ordinal']in (0,1)];out=dict(qualified=False,expected_rows=expected,ledger_sha=ledger.sha())
 if len(c)!=2 or [r['ordinal']for r in c]!=[0,1]or not all(r['object_authority']for r in c)or [r['row']for r in c]!=expected:return dict(out,reason='actual_native_event_cleanup_not_expected_source_rows')
 actual=[decode64(r['selected'])for r in c];similarity=float(torch.dot(actual[0],actual[1]));out['actual_event_cleanup_dot']=similarity;s=[r for r in scope_records if r['stage']=='chronology_selected']
 if len(s)!=1:
  sq=[r for r in panel['events']if r['stage']=='selected_query'];out['actual_native_selected_count']=len(sq[0]['poles'])if len(sq)==1 else None
  return dict(out,reason='actual_two_correct_cleanup_candidates_dot_gt_native_dedup_threshold' if similarity>.88 else 'actual_two_correct_cleanup_candidates_but_no_exact_chronological_selection')
 if s[0]['rows']!=expected:return dict(out,reason='native_selected_event_rows_wrong_authority')
 p=[r for r in scope_records if r['stage']=='chronology_prepared'];phys=[r for r in panel['events']if r['stage']=='physical'and r['prep']]
 if len(p)!=1 or not p[0]['qualified']or len(phys)!=3 or [r['input']['sha256']for r in phys]!=p[0]['input_sha']:return dict(out,reason='native selected source rows but physical chronological prep not qualified')
 return dict(out,qualified=True,reason='actual_event_source_ledger_cleanup_selection_and_physical_order',typed_source_evidence=s[0]['qualified_source_evidence'])
