#!/usr/bin/env python3
"""Prospective G13 native chronology read-only qualification; no teacher, no native writer."""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,time,base64
from pathlib import Path
import numpy as np
import torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import ChronologyScope
from chronology_transition import Observation,observation_from_receipts,paired_physical_audit,qualify_and_fit,bounded_cue
SEED=3621;EOS=50256
PACKET=Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json')
def signature(panel):
 # Hook nesting changes the cap stimulus caller instrumentation metadata only.
 # Preserve raw; parity compares all actual native data excluding caller name/line.
 events=[{k:v for k,v in x.items()if k!='caller'}for x in panel['events']]
 return sha(canonical(dict(actual=panel['actual'],events=events,ranks=panel['ranks'],receipts=panel['receipts'])).encode())
def source_inventory(core,packet):
 rows=packet['rows'];require(len(rows)==48 and len({r['raw_sha']for r in rows})==48,'exact R10 inventory')
 for r in rows:
  require(sha(r['raw'].encode())==r['raw_sha']and list(core.encode_text(r['raw']))==r['bpe']['ids'],'actual full source BPE parity')
  for e in (*r['events'],r['query']):require(list(core.encode_text(e['span']['literal']))==e['standalone_expected_bpe']['ids'],'actual standalone clause BPE parity')
 return rows

def route_observation(source,sc,panel,pin,w):
 """Physical route qualification even if source typed facets aren't preserved.
 Never feed this receipt into transition learning: strict source-preserved join separately.
 """
 try:
  require(panel['owner_after']==pin and panel['W_after']==w,'owner exact')
  def one(stage):
   z=[r for r in sc if r['stage']==stage];require(len(z)==1,'unique '+stage);return z[0]
  require(one('chronology_full_bpe')['exact']and one('chronology_canonical')['exact'],'source exact')
  s=one('chronology_selected');p=one('chronology_prepared');d=one('chronology_decoder');require(p['qualified']and p['order']==[0,1] and not d['modified'],'actual stock chronology')
  def arr(r):
   b=base64.b64decode(r['b64'],validate=True);require(sha(b)==r['sha256']and r['shape']==[64]and r['dtype']=='float32','actual vector bytes');return np.frombuffer(b,dtype=np.float32).copy()
  q=[arr(r)for r in s['selected']];sh=[r['sha256']for r in s['selected']];require(s['rows'][0]!=s['rows'][1]and not np.array_equal(*q),'distinct live rows')
  z=[r for r in sc if r['stage']=='chronology_clause_cleanup'and r['ordinal']in (0,1)];require(len(z)==2 and [r['ordinal']for r in z]==[0,1]and all(r['object_authority']for r in z)and [r['selected']['sha256']for r in z]==sh and [r['row']for r in z]==s['rows'],'exact source object provenance')
  e=panel['events'];prep=[r for r in e if r['stage']=='preparation'];require(len(prep)==1 and [r['sha256']for r in prep[0]['poles']]==sh and prep[0]['q']['sha256']==sh[0],'actual preparation route')
  phys=[r for r in e if r['stage']=='physical'and r['prep']];require(len(phys)==3 and [r['tick']for r in phys]==list(range(phys[0]['tick'],phys[0]['tick']+3))and [r['input']['sha256']for r in phys]==p['input_sha'] and p['input_sha'][:2]==sh,'actual physical source-pole/motor sequence')
  require(any(e['stage']=='decoder_component'and e['pos']==0 for e in panel['events'])and any(r['position']==0 and r['eventful'] and r['full_vocabulary_count']==50257 for r in panel['ranks']),'actual downstream event/read/full score')
  return Observation(source['source_id'],source['raw_sha'],source['group'],source['split'],source['ordered_events'][0]['context'],tuple(x['label']for x in source['ordered_events']),tuple(s['rows']),q[0],q[1],sha(canonical(sc).encode()),sha(canonical(panel).encode()))
 except (RuntimeError,KeyError,ValueError,TypeError,IndexError):return None

def coverage(pairs):
 out={}
 for split in ('fit','cal','heldout'):
  out[split]={}
  for axis in ('chronology','template','query'):
   z=[r for r in pairs if r['split']==split and r['axis']==axis and r['qualified']];out[split][axis]=dict(pairs=len(z),groups=len({r['group']for r in z}))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();pins=json.loads(Path(__file__).with_name('G13_SOURCE_PINS.json').read_text());root=Path(__file__).resolve().parents[3];require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items()),'exact Blue chronology source pins');require(all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact pinned runtime/helpers')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native torch')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);packet=json.loads(PACKET.read_text());before_preflight=nr.digest(core);rows=source_inventory(core,packet);pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout
  # No native sidecar is changed; freeze exact external source packet identity.
  side=sha(PACKET.read_bytes());require(tick==0,'fresh owner no training')
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,owner_before_BPE_preflight=before_preflight,owner_after_BPE_preflight=pin,pins=pins,runtime=rn.ar.RUNTIME,cases=[dict(key=r['source_id'],raw=r['raw'],raw_sha=r['raw_sha'],split=r['split'],group=r['group'],prompt_ids=r['bpe']['ids'])for r in rows],teacher_targets=0,actual_native_ca3_rows=len(ro.w_ca3_attractors),scope='read-only source route and causal physical chronology; no acquisition or correctness claim'))
   def panel(arm,cohort,scope_mode='stock',cue=None):
    out={};scopes={}
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in cohort:
      guard();before=int(core.chemistry.tick);ref=GenerationCase(r['source_id'],str(r['group']),r['raw'],('diagnostic-only',));sc=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'))
        if arm!='stock_bare':stack.enter_context(ChronologyScope(core,r,sc.append,scope_mode,cue).scope())
        ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact pristine owner/W/clock/source-sidecar restore')
      phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(tick+1,end+1)),'actual native physical tick capture')
      modified=[v for v in sc if v['stage']=='chronology_decoder'and v['modified']];consumed=False
      if modified:
       dc=[v for v in events if v['stage']=='decoder_component'and v['pos']==0];require(len(modified)==1 and dc and dc[0]['q']['sha256']==modified[0]['actual']['sha256'],'actual native decoder component consumed the exact modified cue');consumed=True
      z=dict(stage='panel',arm=arm,key=r['source_id'],split=r['split'],group=r['group'],expected=None,exact=None,actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=sc,actual_modified_cue_consumed=consumed,owner_after=pin,W_after=w,sidecar_after=side);z['parity_sha']=signature(z);emit(z);out[r['source_id']]=z;scopes[r['source_id']]=sc
    emit(dict(stage='arm_terminal',arm=arm,n=len(out),owner=pin,W=w,tick=tick,sidecar=side));return out,scopes
   bare,_=panel('stock_bare',rows[:2]);stock,sc=panel('stock',rows)
   require(all(stock[k]['parity_sha']==v['parity_sha']for k,v in bare.items()),'stock wrapper normalized caller-only exact parity');emit(dict(stage='stock_parity',n=2,status='PASS',normalization='cap stimulus caller name/line only; full raw archived'))
   route=[];strict=[]
   for r in rows:
    k=r['source_id'];x=route_observation(r,sc[k],stock[k],pin,w);y=observation_from_receipts(r,sc[k],stock[k],pin,w)
    if x:route.append(x)
    if y:strict.append(y)
    emit(dict(stage='source_authority',key=k,route_qualified=x is not None,strict_typed_qualified=y is not None,rows=list(x.row_ids)if x else None))
   pair0=paired_physical_audit(packet['certificate'],route,stock,sc);cov=coverage(pair0);emit(dict(stage='chronology_gate',route_qualified=len(route),typed_qualified=len(strict),coverage=cov,pairs=pair0))
   # Enough independent matched chronology/semantic invariances in each split.
   gate=all(v['pairs']>=4 and v['groups']>=2 for s in cov.values()for v in s.values())
   if not gate:
    emit(dict(stage='terminal',status='ABSTAIN_PHYSICAL_CHRONOLOGY',reason='insufficient actual matched two-event source poles/physical preparation/decoder sum',owner=pin,W=w,tick=tick,sidecar=side,train_ticks=0,wall=time.monotonic()-start,release_permitted=False));return
   revkeys={r[k]for r in pair0 if r['qualified']and r['axis']=='chronology'for k in ('left','right')};reverse,rsc=panel('reverse_physical_prep',[r for r in rows if r['source_id']in revkeys],'reverse')
   pair1=paired_physical_audit(packet['certificate'],route,stock,sc,reverse,rsc);emit(dict(stage='reverse_pair_audit',pairs=pair1))
   require(all(r.get('reverse_qualified')for r in pair1 if r['qualified']and r['axis']=='chronology'),'actual reverse same-multiset physical matched source-pair route')
   # Only actual strictly typed physically joined FIT/CAL; no held observations in API.
   models=qualify_and_fit([x for x in strict if x.split!='heldout'],lambda r:emit(dict(stage='detached_transition',**r)),seed=SEED)
   if models is None:
    emit(dict(stage='terminal',status='ABSTAIN_TRANSITION_CAL',reason='physical chronology gate passed but no independent observed-pole predictor qualification',owner=pin,W=w,tick=tick,sidecar=side,train_ticks=0,wall=time.monotonic()-start,release_permitted=False));return
   heldkeys={x.source_id for x in strict if x.split=='heldout'};held=[r for r in rows if r['source_id']in heldkeys];require(len(held)>=8 and len({r['group']for r in held})>=2,'independent eligible held source groups')
   for name in ('adaptive','fixed','dense','frozen','deranged','rotated'):
    b=models['adaptive'if name=='rotated'else name];mode='rotated'if name=='rotated'else'bridge';p0,_=panel('transition_'+name,held,mode,lambda q,first,m:bounded_cue(b,q,first,m,seed=SEED));used=sum(p['actual_modified_cue_consumed']for p in p0.values());emit(dict(stage='transition_native_read_summary',arm=name,n=len(p0),actual_cue_consumed=used,teacher_targets=0,semantic_claim=False))
   emit(dict(stage='terminal',status='COMPLETE_READ_ONLY',owner=pin,W=w,tick=tick,sidecar=side,train_ticks=0,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
