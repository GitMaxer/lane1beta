"""Fresh exposed cohort within-run V18 qualification and read-only field audit.
Historical observed receipt parity is not full historical runtime equality.
"""
import base64,datetime,gc,gzip,hashlib,json,math,resource,shutil
from collections import defaultdict
from pathlib import Path
from owner_diff_v12c import snapshot_fields
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism import flat as fl
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
EXPECTED_PRIOR='43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e'
OLD_OWNER='7467c347e3cba031ff6dacb5be69a5019b1beec074a56b27a08c94e82ecdee21'
EXACT_STAGES=('initial_anchor','writer','native_pair_credit','train_query','scoped_ca3_write','scoped_native_trace','ca3_write','training','scoped_wave_summary','wave_source_summary','scoped_cleanup','scoped_apical','scoped_selected_row','scoped_query_begin','margin_floor','protection_span')
PANEL_TAGS=('pre-A-same-mode','post-A-96','B-before-B')
def req(v,m):
 if not v:raise RuntimeError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def h(x):return hashlib.sha256(canon(x)).hexdigest()
def file_sha(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):d.update(b)
 return d.hexdigest()
class ObservedParity:
 def __init__(self,prior):
  prior=Path(prior);req(file_sha(prior)==EXPECTED_PRIOR,'source-only original observed receipt pin')
  self.expected=defaultdict(list);self.actual=defaultdict(list);self.pair_ids=[];self.prior_start=None
  for line in prior.open():
   r=json.loads(line)
   if 'credit_arm'in r or r['stage']=='arm_start':continue
   if r['stage']=='start':self.prior_start=r
   item=self.item(r)
   if item:self.expected[item[0]].append(h(item[1]))
 def item(self,r):
  stage=r['stage']
  if stage in EXACT_STAGES:return stage,r
  if stage=='panel' and r['tag']in PANEL_TAGS:
   # Sole exclusion is raw owner_after, not a normalized owner digest claim.
   return 'panel:'+r['tag'],{k:v for k,v in r.items()if k!='owner_after'}
  if stage=='A_checkpoint':return stage,{k:v for k,v in r.items()if k!='owner'}
  return None
 def observe(self,r):
  if 'credit_arm'in r:return
  if r['stage']=='start':
   fields=('seed','owner','cases','source_declaration','source','torch','facet_source_sha','facet_support_sha','transport_sha')
   req(all(h(r[k])==h(self.prior_start[k])for k in fields),'same exact pristine source/BPE/native runtime inventory')
  if r['stage']=='native_pair_credit':self.pair_ids.append(r['pair_id'])
  item=self.item(r)
  if item:self.actual[item[0]].append(h(item[1]))
 def result(self):
  out={}
  for k,expected in self.expected.items():
   actual=self.actual[k];out[k]=dict(expected=len(expected),actual=len(actual),exact=sum(a==b for a,b in zip(expected,actual)),historical_sha=h(expected),current_sha=h(actual))
  return dict(prior_raw_sha=EXPECTED_PRIOR,observed_only=True,full_historical_owner_equality_required=False,all_observed_receipts_exact=all(r['expected']==r['actual']==r['exact']for r in out.values())and set(self.expected)==set(self.actual),stages=out)
def fields_file(folder,name,snapshot,guard):
 guard();fields=snapshot_fields(snapshot,data_sha256);guard()
 req(fields['n']<=1500000,'bounded complete typed field count')
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);p=folder/(name+'.fields.json.gz')
 digest=hashlib.sha256();n=0;buf=bytearray();encoder=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
 with p.open('xb')as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0)as z:
   for chunk in encoder.iterencode(fields):
    b=chunk.encode();buf.extend(b)
    if len(buf)>=1<<20:
     n+=len(buf);req(n<=512*1024**2,'bounded complete field export');digest.update(buf);z.write(buf);buf.clear();guard()
   if buf:n+=len(buf);req(n<=512*1024**2,'bounded final field export');digest.update(buf);z.write(buf)
 out=dict(file=p.name,raw_sha=digest.hexdigest(),raw_bytes=n,gzip_sha=file_sha(p),gzip_bytes=p.stat().st_size,fields=fields['n'],field_merkle=fields['field_merkle'],raw_owner=fields['raw_owner'])
 del fields;gc.collect();guard();return out
def provenance(snapshot,pair_ids):
 records=snapshot['core']['language_memory_records']
 req(type(records)is list and len(records)==len(pair_ids)==96 and len(set(pair_ids))==96 and [r.get('pair_id')for r in records]==pair_ids,'exact actual language-memory record/teacher inventory')
 times=[]
 for i,r in enumerate(records):
  t=r.get('observed_at');req(type(t)is str,'actual native provenance wall clock')
  dt=datetime.datetime.fromisoformat(t);req(dt.tzinfo is not None and dt.utcoffset()==datetime.timedelta(0),'actual UTC provenance')
  times.append(dict(path=['core','language_memory_records',i,'observed_at'],pair_id=r['pair_id'],value=t))
 return dict(raw_rng=data_sha256(snapshot['rng']),raw_organism_rng=data_sha256(snapshot['organism_python_rng']),raw_provenance=data_sha256(records),observed_at=times,normalization_applied=False)
def dependency_snapshot(core):
 ro=core.dendritic_plateau_readout
 names=tuple(fl._APICAL_CACHE_DEPENDENCIES)
 return dict(raw_live_stamp=core._language_apical_memory_stamp(ro),dependencies={n:dict(content_sha=data_sha256(getattr(ro,n)),shape=list(getattr(ro,n).shape),dtype=str(getattr(ro,n).dtype))if hasattr(getattr(ro,n,None),'shape')else None for n in names},threshold=float(ro.apical_min_resonance))
def cache_snapshot(core):
 c=getattr(core,'_apical_episode_cache',None);deps=dependency_snapshot(core)
 if c is None:return dict(present=False,raw_cache_sha=data_sha256(None),live_dependencies=deps)
 if not isinstance(c,dict):return dict(present=True,diagnostic_supported=False,raw_cache_sha=data_sha256(c),cache_type=type(c).__name__,live_dependencies=deps)
 key=c.get('key');key_ok=type(key)is tuple and len(key)==3 and key[0]=='torch.float32' and key[1]==(64,)and type(key[2])is bytes and len(key[2])==256
 return dict(present=True,diagnostic_supported=key_ok,raw_cache_sha=data_sha256(c),historical_stamp=c.get('memory_stamp'),live_dependencies=deps,semantic=dict(key=dict(dtype=key[0],shape=list(key[1]),b64=base64.b64encode(key[2]).decode(),sha256=hashlib.sha256(key[2]).hexdigest())if key_ok else None,pole_idx=c.get('pole_idx'),resonance=c.get('resonance'),trace=list(c.get('trace')or[]),trace_status=c.get('trace_status')))
def cold_export(core,saved,folder,restore,guard,owner_digest,W_raw_sha,rng_digest,sidecar_digest,bank_digest,emit):
 # Entire cold probe discarded and exact original actual snapshot restored.
 original=cache_snapshot(core);emit(dict(stage='historical_cache_diagnostic',actual=original,raw_state_equality_claim=False,scope='read-only actual cache presence'))
 if not original.get('diagnostic_supported',False):
  emit(dict(stage='cold_cache_diagnostic',status='NOT_APPLICABLE',reason='no actual historical cache or unsupported key',historical_cache_present=original['present'],raw_state_equality_claim=False));return
 try:
  restore();guard();restored_historical=cache_snapshot(core)
  req(restored_historical['raw_cache_sha']==original['raw_cache_sha'],'exact restored historical cache bytes')
  req(int(getattr(core,'_evaluation_depth',0))==0 and not bool(core._require_life().training_active),'exact quiescent disposable cache diagnostic')
  require_quiescent_prediction_credit(core.spiking_language_loop,'within-owner explicit cold cache diagnostic')
  old_w=W_raw_sha();old_rng=rng_digest();old_side=sidecar_digest();old_bank=bank_digest();old_owner=owner_digest();tick=int(core.chemistry.tick)
  fl._APICAL_CACHE_ADMISSIONS.pop(core,None);core._apical_episode_cache=None
  cold=cache_snapshot(core)
  req(cold['live_dependencies']==restored_historical['live_dependencies'] and W_raw_sha()==old_w and rng_digest()==old_rng and sidecar_digest()==old_side and bank_digest()==old_bank and core.chemistry.tick==tick and owner_digest()!=old_owner,'explicit derived cache invalidation only observed')
  snapshot=core.export_runtime_state(reuse_tensors=True,versions={});ix=fields_file(folder,'explicit_cold',snapshot,guard)
  req(ix['raw_owner']==owner_digest(),'exact cold actual full field fingerprint')
  del snapshot
  emit(dict(stage='cold_cache_diagnostic',status='COLD_FIELD_EXPORT_COMPLETE',fields=ix,cache_before=original,restored_historical_cache=restored_historical,cache_after=cold,raw_historical_owner=old_owner,cold_raw_owner=owner_digest(),W=old_w,rng=old_rng,clock=tick,sidecar=old_side,bank=old_bank,raw_state_equality_claim=False))
 finally:
  restore();req(owner_digest()==data_sha256(saved),'exact actual historical raw rollback after cold diagnostic')
  emit(dict(stage='cold_cache_restored',owner=owner_digest(),raw_historical_owner_restored=True))
