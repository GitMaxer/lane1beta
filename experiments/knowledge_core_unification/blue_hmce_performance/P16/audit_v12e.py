#!/usr/bin/env python3
"""Independent actual V12e portability + same-source phase witness (read-only)."""
import argparse,collections,datetime,hashlib,json,math,sys
from pathlib import Path
import numpy as np
PERF=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PERF/'P12'),str(PERF/'P10'),str(PERF/'P11')]
from audit_cache_v12d import (prefix_read,req,sha,canon,ASCII_BPE,native_sha,tensor_native_sha,tensor,tensors,field_scan,diff_verify,allowed_path,validate_dep_leaves,historical,call_sequence,training,classify,direct_probe,invalidation,free_panel,f32)
ARMS=('bare_A','passive_original_no_reencode')
MODES=('historical_restored','explicit_cold')
EOS=50256
def eq(a,b,m):req(a==b,m)
def counts(frames):
 n=dict(frames=len(frames),zonal_ticks=0,spike_ticks=0,spike_sum=0.,recurrent_only_ticks=0)
 for f in frames:
  q=f['final'];v=np.frombuffer(tensor(q),dtype=np.dtype(q['dtype']))
  q=f['spikes'];s=np.frombuffer(tensor(q),dtype=np.dtype(q['dtype']))
  n['zonal_ticks']+=int((v>=0).any());n['spike_ticks']+=int((s>0).any());n['spike_sum']+=float(np.sum(s,dtype=np.float64));n['recurrent_only_ticks']+=int((v==-2).all())
 return n
def cosine(a,b):
 x=a.astype(np.float64);y=b.astype(np.float64);d=np.linalg.norm(x)*np.linalg.norm(y)
 return None if d==0 else float(x@y/d)
def free_first(f):
 rank=f['ranks'][0];req(rank['position']==0 and rank['prefix']==[],'actual no caller prefix')
 if not rank['eventful']:return None
 hits=[]
 for e in f['events']:
  if e['stage']=='decoder_component' and e['pos']==0 and e['prefix']==[]:
   q=e['read'];b=tensor(q)
   if tensor_native_sha(b,q['shape'],q['dtype'])==rank['feature_sha256']:
    hits.append((e,np.frombuffer(b,dtype='<f4')))
 req(hits,'actual full-vocab native free read join')
 e,x=hits[-1];rec=sha(canon({'event':e,'rank':rank,'receipt':f['receipts'][0],'source':f['source']}))
 sc=np.frombuffer(__import__('base64').b64decode(rank['score_f32_b64'],validate=True),dtype='<f4')
 return dict(read=x,score=sc,read_sha=e['read']['sha256'],receipt_sha=rec)
def lesson(t,x,before,after):
 wr=t['writer'];ev=t['teacher_events'];tr=t['training'];req(len(wr)==2 and len([r for r in t['ordinary_records'] if r['stage']=='native_pair_credit'])==1,'actual teacher inventory')
 rec=next(r for r in t['ordinary_records'] if r['stage']=='native_pair_credit');credits=rec['actual'];req(len(credits)==2 and tr['lessons']==[x['key']] and tr['start_tick']==before['tick'] and tr['end_tick']==after['tick'] and tr['physical_ticks']==10 and tr['expected_positions']==2,'actual ordinary lesson ticks')
 req(after['updates']-before['updates']==tr['scored'],'actual ordinary update count')
 req(wr[0]['w_before']==before['W'] and wr[0]['w_after']==wr[1]['w_before'] and wr[1]['w_after']==after['W'],'actual pre/post W lineage')
 frames=[e for e in ev if e['stage']=='physical'];req([e['tick']for e in frames]==list(range(before['tick']+1,after['tick']+1)),'actual teacher complete physical frame sequence')
 req([e['prompt']for e in ev if e['stage']=='raw_query']==[x['prompt']],'actual same-source teacher prompt')
 tensor_count=tensors(ev);out=[];target=x['response_ids']+[EOS]
 for j,(r,c) in enumerate(zip(wr,credits)):
  req(r['source']==x['key'] and r['source_sha']==x['raw_sha'] and r['teacher_target']==c['target_token_id']==target[j] and r['position']==c['target_position']==j and c['prefix_ids']==target[:j] and r['candidate_status']=='passive_unmodified_native_writer','actual original writer/source/teacher prefix')
  req(r['actual_phase']['onset']==(j==0) and r['scored']==c['mesh_event_available'],'actual phase and activity')
  req(r['receipt_sha']==sha(canon({k:v for k,v in r.items()if k!='receipt_sha'})),'actual original receipt digest')
  ft=[f for f in frames if f['tick'] in r['ticks']];req([f['tick']for f in ft]==r['ticks'],'actual teacher phase physical tick join')
  z=dict(position=j,eventful=r['scored'],target=target[j],physical=counts(ft),W_before=r['w_before'],W_after=r['w_after'],actual_W_norm=r['w_applied'])
  if r['scored']:
   read=f32(r,'teacher_read',516);sc=f32(r,'scores',50257)
   req(r['target_col']==target[j] and np.argmax(sc)==c['predicted_before_update'] and float(sc[target[j]])==r['target_score'] and float(sc.max())==r['top_score'],'actual pre-write native full-vocab score')
   cert=r['delta_certificate'];req(cert['before']==r['w_before'] and cert['expected_after']==r['w_after'] and abs(cert['rounded_norm']-r['w_applied'])<=2e-6 and r['actual_delta_norm']==r['w_applied'],'actual represented delta certificate')
   matches=[e for e in ev if e['stage']=='decoder_component' and e['pos']==j and e['prefix']==target[:j] and e['read']['sha256']==r['teacher_read_sha']]
   req(matches or j==1,'actual pre-W onset cap exact read')
   others=np.arange(50257)!=target[j];z.update(read_sha=r['teacher_read_sha'],score_sha=r['scores_sha'],argmax=int(sc.argmax()),target_margin=float(sc[target[j]]-sc[others].max()),actual_read_cap_join=bool(matches),read_norm=float(np.linalg.norm(read.astype(np.float64))))
  else:req(r['w_before']==r['w_after'] and r['w_applied']==0,'eventless no update')
  out.append(z)
 eq(t['teacher_before_write_cap_verified'],bool(out[0]['eventful'] and out[0].get('actual_read_cap_join')),'actual onset pre-write witness flag')
 cs=call_sequence(t['cache_calls']);eq(cs['signature'],t['cache_semantic_call_sha'],'actual teacher cache semantic')
 return dict(positions=out,physical=counts(frames),tensor_count=tensor_count,cache=cs)
def run(raw,folder,vocab,p12):
 rows,prefix=prefix_read(raw)
 if not rows:return dict(prefix=prefix,terminal=None)
 start=rows[0];req(start['stage']=='start' and start['seed']==3601,'fixed owner/seed')
 pinpath=Path(__file__).with_name('V12E_SOURCE_PINS_FROZEN.json');pins=json.loads(pinpath.read_text());eq(start['pins'],pins,'exact frozen runner source pins')
 req(all(sha((PERF.parent/k).read_bytes())==v for k,v in pins.items()),'actual frozen sources')
 pa=p12.read_bytes();p=json.loads(pa);req(sha(pa)==start['prior_independent']['p12_audit_sha']=='9e18adeed5d91d2f0091e544af75190421b2ddedce2f0402ef097a8a3406995d' and p['terminal']['status']=='SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_PASS' and p['terminal']['raw_strict_parity_waived'] is False,'prior independent scoped-only P12 actual pin')
 eq(start['owner'],p['initial_owner'],'same pristine actual owner')
 probes={x['key']:x for x in start['probe']};req(len(probes)==4,'four sources')
 bpe=ASCII_BPE(vocab)
 for k,x in probes.items():req(x['split']=='train' and sha(x['prompt'].encode())==x['raw_sha'] and bpe.encode(x['prompt'].encode())==x['prompt_ids'] and x['response_ids'][0] not in x['prompt_ids'],'actual hidden badge source BPE')
 out={};allow=[allowed_path(i) for i in range(4)];base=None
 states=[r for r in rows if r['stage']=='current_portability_state']
 for z in states:
  arm=z['arm'];h=historical(z['historical_cache']);m=z['raw_training_parity'];post=dict(owner=m['raw_owner'],W=m['W'],tick=40,updates=8);seq=call_sequence(z['training_cache_calls']);ix=z['fields'];f={};targets=[]
  t=training(rows,arm,list(probes.values()),start['owner'],dict(z,owner=post))
  if base is None:
   base=z
   for _ in field_scan(folder/ix['file'],ix,f,allow,targets):pass
   diff=None;req(z['raw_field_diff'] is None,'reference raw fields')
  else:
   bf={};bt=[];diff=diff_verify(field_scan(folder/base['fields']['file'],base['fields'],bf,allow,bt),field_scan(folder/ix['file'],ix,f,allow,targets),allow,z['raw_field_diff'])
   eq(classify(z['raw_field_diff']),z['classified'],'only actual cache stamp fields')
   eq(bf,out['bare_A']['fields'],'exact reference full typed export repeat')
  eq(f['raw_owner'],m['raw_owner'],'actual full typed export owner SHA')
  d=validate_dep_leaves(targets,h)
  for i,q in enumerate(m['timestamps']):
   req(q['path']==['core','language_memory_records',i,'observed_at'] and q['value']==f['timestamps'][allowed_path(i)]['value'] and q['pair_id']==t['credits'][i]['pair_id'],'actual exact approved timestamp leaf')
  for k in ('W','ticks','native','pair_credit','raw_rng','raw_organism_rng','normalized_provenance'):eq(m[k],base['raw_training_parity'][k],'same actual non-cache owner '+k)
  eq(h['semantic'],base['historical_cache']['semantic'],'actual historical payload')
  eq(h['live_dependencies']['dependencies'],base['historical_cache']['live_dependencies']['dependencies'],'actual six live tensors')
  eq(seq['signature'],call_sequence(base['training_cache_calls'])['signature'],'actual cache train sequence')
  eq(z['raw_strict_parity'],m['normalized_owner']==base['raw_training_parity']['normalized_owner'],'raw strict parity not waived')
  direct={}
  for r in rows:
   if r['stage']=='current_direct_cache' and r['arm']==arm:direct[r['mode']]=direct_probe(r,post,h)
  out[arm]=dict(fields=f,field_diff=diff,classification=z['classified'],raw_strict_parity=z['raw_strict_parity'],owner=post,historical=h,dependency_joins=d,train_cache=seq,teaching=t,direct=direct)
 cold=next((r for r in rows if r['stage']=='anchor_cold_exact_noncache'),None);gate=next((r for r in rows if r['stage']=='phase_gate'),None)
 term=next((r for r in rows if r['stage']=='terminal'),None);pairs={};free={}
 if gate:
  req(cold and list(out)==list(ARMS) and all(set(x['direct'])==set(MODES) for x in out.values()) and not out[ARMS[1]]['raw_strict_parity'],'fresh complete scoped gate, raw strict fail persists')
  direct_sigs=[(z['sequence']['signature'],z['recomputed_payload']) for a in ARMS for z in out[a]['direct'].values()]
  req(all(z==direct_sigs[0]for z in direct_sigs),'actual all four direct history/cold lookup scopes exact')
  req(all(all(type(v)is bool and v for v in x.values())for x in gate['qualification'].values()),'all exact explicit fresh scoped gates')
  anchor=cold['original_raw'];coldstamp=cold['explicit_cold_raw'];eq(anchor,out[ARMS[1]]['owner'],'actual passive historical anchor')
  req(coldstamp['owner']!=anchor['owner'] and all(anchor[k]==coldstamp[k]for k in ('W','tick','updates')),'distinct cold raw state, exact W/tick/update')
  d=cold['field_diff'];req(d['non_timestamp_differences'] and not d['reviewed_timestamp_differences'] and all(z['path'][:2]==['core','_apical_episode_cache']for z in d['non_timestamp_differences']),'reported cold diff only cache, no durable independent cold tree')
  invalidation(cold['invalidation']);req(gate['anchor']==anchor and gate['active_credit'] is False and gate['raw_strict_parity_waived'] is False,'phase gate no activation')
  hist=out[ARMS[1]]['historical']
  for r in rows:
   if r['stage']=='free_phase':
    k=(r['source'],r['mode']);req(k not in free,'unique actual free probe');f=r['panel'];r2=dict(r)
    if r['mode']=='explicit_cold':r2['invalidation']=cold['invalidation']
    free[k]=(f,free_panel(r2,probes[k[0]],anchor,hist,bpe))
   elif r['stage']=='phase_pair':
    k=(r['source'],r['mode']);req(k in free and k not in pairs,'actual paired teacher/free')
    stamp=anchor if k[1]=='historical_restored' else coldstamp;f,fa=free[k];x=probes[k[0]];t=r['teacher'];join=r['join']
    req(r['starting_raw']==f['owner_before']==stamp and r['original_historical_anchor']==anchor and r['raw_historical_rollback_exact'] is True and r['training_updates_discarded'] is True and r['teacher_original_writer'] is True,'same raw branch native teacher/free, exact historical restore')
    req(r['teacher_recovery']==0 and r['free_recovery']==1 and r['teacher_full_window'] is True and r['free_release'] is True and r['train_and_free_policy_identical'] is False,'natural policy difference')
    ta=lesson(t,x,stamp,r['actual_teacher_post_before_discard']);tf=t['writer'][0];ff=free_first(f)
    eq(r['free_signature'],fa['raw_native_signature'],'actual free content hash')
    sig=sha(canon(dict(writer=t['writer'],events=t['teacher_events'],cache=t['cache_semantic_call_sha'],ordinary=t['ordinary_records'],training=t['training'])));eq(sig,r['teacher_signature'],'actual teacher content hash')
    te=[e for e in t['teacher_events'] if e['stage']=='physical' and e['tick']<=tf['ticks'][-1]];fe=[e for e in f['events'] if e['stage']=='physical' and e['tick']<=f['receipts'][0]['tick_after']]
    eq(te,join['teacher_frames'],'actual first teacher physical stream');eq(fe,join['free_frames'],'actual first free physical stream')
    tq=next(e for e in t['teacher_events'] if e['stage']=='selected_query');fq=next(e for e in f['events'] if e['stage']=='selected_query')
    eq(tq['q']['sha256']==fq['q']['sha256'],join['query_exact'],'actual same-source selected q')
    eq(tq['poles']==fq['poles'],join['poles_exact'],'actual same-source poles')
    oq=[]
    for a,b in zip(te,fe):
     keys=('input','mesh','router','weights','active','final','spikes');oq.append(dict(teacher_tick=a['tick'],free_tick=b['tick'],exact={z:a[z]['sha256']==b[z]['sha256'] if isinstance(a[z],dict) else a[z]==b[z] for z in keys}))
    both=tf['scored'] and ff is not None;eq(bool(both),join['qualified'],'actual eventful phase availability')
    local=dict(qualified=bool(both),query_exact=join['query_exact'],poles_exact=join['poles_exact'],teacher_onset_window=counts([e for e in te if not e['prep']]),free_onset_window=counts([e for e in fe if not e['prep']]),ordinal=oq)
    if both:
     tr=f32(tf,'teacher_read',516);ts=f32(tf,'scores',50257);col=tf['target_col'];mask=np.arange(50257)!=col
     co=cosine(tr,ff['read']);tm=float(ts[col]-ts[mask].max());fm=float(ff['score'][col]-ff['score'][mask].max())
     req(abs(co-join['read_cos'])<2e-6 and tm==join['teacher_target_margin'] and fm==join['free_target_margin'],'actual pre-W same-source phase read/score compare')
     eq(ff['receipt_sha'],join['free_receipt'],'actual free join receipt');eq(tf['receipt_sha'],join['teacher_receipt'],'actual teacher join receipt')
     local.update(read_cos=co,teacher_target_margin=tm,free_target_margin=fm,teacher_argmax=int(ts.argmax()),free_argmax=int(ff['score'].argmax()),teacher_read_sha=tf['teacher_read_sha'],free_read_sha=ff['read_sha'])
    pairs[k]=dict(mode=k[1],source=k[0],teacher=ta,free=fa,join=local,teacher_signature=sig,free_signature=fa['raw_native_signature'],native_reported_join=join)
  for source in probes:
   if all((source,m) in pairs for m in MODES):
    a,b=(pairs[(source,m)]for m in MODES)
    req(a['teacher_signature']==b['teacher_signature'] and a['free_signature']==b['free_signature'] and a['native_reported_join']==b['native_reported_join'] and a['teacher']['cache']['signature']==b['teacher']['cache']['signature'] and a['free']['cache']['signature']==b['free']['cache']['signature'],'actual cache mode phase signatures exact')
 if term:
  req(term['active_credit'] is False and term['raw_strict_parity_waived'] is False and term['release_permitted'] is False,'no raw parity waiver or active credit')
  if term['status']=='SCOPED_SAME_OWNER_PHASE_WITNESS_COMPLETE':
   req(len(pairs)==8 and len(free)==8 and term['actual_owner_restored'] is True and term['prior_V12b_V12c_raw_fail_preserved'] is True and term['independent_eventful_joins']==sum(pairs[(s,MODES[0])]['join']['qualified'] for s in probes),'full actual strict phase scope and final exact rollback')
 return dict(prefix=prefix,prior_P12_sha=sha(pa),states=out,reported_cold_diff=cold,cold_tree_not_durably_exported=True,phase_gate=gate,pairs=list(pairs.values()),terminal=term)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('fields',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--p12',type=Path,default=PERF/'P12/result.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.raw,a.fields,a.vocab,a.p12);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['prefix'],list(d['states']),len(d['pairs']),d['terminal']['status']if d['terminal']else'PARTIAL')
