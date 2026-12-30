#!/usr/bin/env python3
"""Independent actual V14 stock-only safety audit. Pure Python/NumPy, no owner."""
from pathlib import Path
import argparse,base64,collections,hashlib,json,math,re,struct,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];PIN=Path(__file__).with_name('V14_STOCK_SOURCE_PINS_FROZEN.json')
ARMS=('stock_bare','v14_default','v14_observe','v14_locked_experimental_request')
PREFIX=b'ziwago.trainer-handoff.data.v1\0'
VOCAB_PIN='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783';MERGES_PIN='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5';EOS=50256
def req(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def native_sha(v):
 def put(h,t,b=b''):h.update(t+struct.pack('>Q',len(b))+b)
 def visit(h,x):
  if x is None:put(h,b'n')
  elif type(x)is bool:put(h,b'b',b'1'if x else b'0')
  elif type(x)is int:put(h,b'i',str(x).encode('ascii'))
  elif type(x)is float:put(h,b'f',struct.pack('>d',x))
  elif type(x)is str:put(h,b's',x.encode())
  elif type(x)is bytes:put(h,b'y',x)
  elif type(x)in (list,tuple):
   put(h,b'l'if type(x)is list else b'q',struct.pack('>Q',len(x)))
   for z in x:visit(h,z)
  elif type(x)is dict:
   put(h,b'd',struct.pack('>Q',len(x)));keys=[]
   for k in x:
    t=hashlib.sha256();visit(t,k);keys.append((t.digest(),k))
   for _,k in sorted(keys):visit(h,k);visit(h,x[k])
  else:raise TypeError(type(x))
 h=hashlib.sha256(PREFIX);visit(h,v);return h.hexdigest()
def tensor_native_sha(b,shape,dtype='float32'):
 raw=str(('torch.'+dtype,tuple(shape))).encode('ascii')+b'\0'+hashlib.sha256(b).digest()
 return sha(PREFIX+b't'+struct.pack('>Q',len(raw))+raw)
def tensor(row):
 b=base64.b64decode(row['b64'],validate=True);req(sha(b)==row['sha256'],'actual tensor payload hash')
 d=np.dtype(row['dtype']).newbyteorder('<');req(len(b)==math.prod(row['shape'])*d.itemsize,'actual tensor shape/dtype length');a=np.frombuffer(b,dtype=d);req(np.isfinite(a).all(),'actual finite tensor');return b
def tensors(v):
 if isinstance(v,dict):
  if {'b64','sha256','shape','dtype'}<=set(v):tensor(v);return 1
  return sum(tensors(x)for x in v.values())
 if isinstance(v,list):return sum(tensors(x)for x in v)
 return 0
class ASCII_BPE:
 """Independent byte BPE on explicitly ASCII fixed source inventory."""
 def __init__(self,vocab):
  merge=vocab.with_name('merges.txt');req(sha(vocab.read_bytes())==VOCAB_PIN and sha(merge.read_bytes())==MERGES_PIN,'exact public GPT2 assets')
  self.vocab=json.loads(vocab.read_text());self.rev={v:k for k,v in self.vocab.items()};req(set(self.rev)==set(range(50257)),'complete native vocabulary')
  bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy();q=0
  for i in range(256):
   if i not in bs:bs.append(i);cs.append(256+q);q+=1
  self.enc=dict(zip(bs,map(chr,cs)));self.dec={v:k for k,v in self.enc.items()}
  ls=merge.read_text().splitlines();self.merges={tuple(x.split()):i for i,x in enumerate(ls[1:]) if x.strip()};self.cache={}
 def piece(self,t):return bytes(self.dec[x]for x in self.rev[t])
 def decode(self,ids):return b''.join(self.piece(t)for t in ids).decode('utf-8','replace')
 def encode(self,raw):
  txt=raw.decode('ascii');txt=' '+txt.strip();tokens=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+",txt)
  req(''.join(tokens)==txt,'exact ASCII lexical split')
  ret=[]
  for t in tokens:
   if t in self.cache:ret.extend(self.cache[t]);continue
   g=''.join(self.enc[x]for x in t.encode());word=tuple(g)
   if g in self.vocab:ids=[self.vocab[g]]
   else:
    while len(word)>1:
     p=min(zip(word,word[1:]),key=lambda k:self.merges.get(k,10**9))
     if p not in self.merges:break
     w=[];i=0
     while i<len(word):
      if i+1<len(word)and(word[i],word[i+1])==p:w.append(word[i]+word[i+1]);i+=2
      else:w.append(word[i]);i+=1
     word=tuple(w)
    ids=[self.vocab[x]for x in word]
   self.cache[t]=ids;ret.extend(ids)
  req(b''.join(self.piece(x)for x in ret)==b' '+raw,'actual BPE byte reconstruction')
  return ret
def prefix_read(path):
 h=hashlib.sha256();rows=[];size=path.stat().st_size;used=0
 with path.open('rb') as f:
  while used<size:
   l=f.readline(size-used)
   if not l.endswith(b'\n'):break
   used+=len(l);h.update(l);rows.append(json.loads(l))
 return rows,dict(initial_size=size,complete_bytes=used,complete_lines=len(rows),sha256=h.hexdigest(),trailing_partial_bytes=size-used)
def inventory(start,bpe):
 sys.path.insert(0,str(ROOT/'blue_hmce_engineering'))
 from compact_v7 import compact_inventory,DirectionV7
 from crossed_v7 import Source
 all_v7=compact_inventory('kind');train=[s for s in all_v7 if s.split in ('fit','cal')]
 cats=('known_relation_paraphrase','new_ordered_role_pair','new_fact_composition','new_verified_attribute_kind','unknown_ref_geometry')
 selected=[next(s for s in all_v7 if s.category==k)for k in cats]
 selected.append(Source('v14-stock-unknown-grammar',0,b'A parcel sits on the shelf. Report its kind.','heldout','unknown_grammar',-1,'kind'))
 proto=json.loads((ROOT/'blue_hmce_research/R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());pair=next(x for x in proto['certificate']['pairs']if x['axis']=='chronology'and x['split']=='heldout');req(pair==start['chronology_pair'],'exact frozen chronology pair')
 by={r['source_id']:r for r in proto['rows']};chron=[by[pair[x]]for x in ('left','right')]
 req(start['train_source_enrollment']==[dict(source=s.source_id,raw_sha=s.digest,split=s.split)for s in train]and len(train)==48,'exact isolated train FIT/CAL source inventory')
 entries=[];occ=[];cases={};direction=DirectionV7(enabled=True,seed=3677);req(direction.enroll(train)['qualified'],'exact detached source-only enrollment geometry')
 def add(k,raw,revision,split,kind,packet):
  raw_sha=sha(raw);source_sha=sha(canon(dict(kind=kind,source=k,revision=revision,raw_sha=raw_sha,split=split,packet_sha=sha(packet))))
  ids=bpe.encode(raw);pieces=[bpe.piece(i)for i in ids]
  occurrence=sha(canon(dict(source_id=k,revision=revision,scheme='v7',raw_sha=raw_sha,ids=ids,piece_shas=[sha(x)for x in pieces])))if kind=='v7'else sha(canon(dict(source=source_sha,ids=ids,piece_shas=[sha(x)for x in pieces])))
  entries.append(dict(kind=kind,source=k,revision=revision,raw=raw.decode(),raw_sha=raw_sha,source_sha=source_sha,split=split))
  o=dict(source=k,revision=revision,source_sha=raw_sha,occurrence_sha=occurrence,ids=ids,pieces_b64=[base64.b64encode(x).decode()for x in pieces],evidence='native_tokenizer_preflight');occ.append(o);return o
 for s in train:add(s.source_id,s.raw,s.revision,s.split,'v7',b'')
 for i,(r,s)in enumerate(zip(start['cases'][:6],selected)):
  req(r['key']==s.source_id and r['prompt']==s.prompt and r['raw_sha']==s.digest and r['kind']=='v7'and r['known']==(i<4)and r['category']==s.category,'actual held known/unknown source inventory')
  o=add(s.source_id,s.raw,s.revision,s.split,'v7',b'');req(r['prompt_ids']==o['ids']and r['pieces_b64']==o['pieces_b64']and r['occurrence_sha']==o['occurrence_sha'],'actual source BPE occurrence digest')
  dr=direction.direction(s.raw);cases[r['key']]=dict(r,occurrence_sha=o['occurrence_sha'],direction=dr)
 for i,(r,s)in enumerate(zip(start['cases'][6:],chron)):
  req(r['key']==s['source_id']and r['prompt']==s['raw']and r['raw_sha']==s['raw_sha']and r['known']is None and r['kind']=='chronology'and r['category']=='chronology_pair_'+str(i),'exact frozen actual chronology source')
  o=add(r['key'],r['prompt'].encode(),int(s.get('revision',0)),s['split'],'chronology',canon(s));req(o['ids']==r['prompt_ids']==s['bpe']['ids']and o['pieces_b64']==r['pieces_b64']==s['bpe']['pieces_b64'],'actual whole chronology BPE')
  for e in (*s['events'],s['query']):req(bpe.encode(e['span']['literal'].encode())==e['standalone_expected_bpe']['ids'],'actual independent chronology standalone literal BPE')
  cases[r['key']]=dict(r,occurrence_sha=o['occurrence_sha'],chronology_packet=s)
 req(len(entries)==56 and len(cases)==8 and len({x['raw_sha']for x in entries})==56 and len({tuple(x['ids'])for x in occ})==56,'actual independent source/BPE inventory')
 return cases,entries,sorted(occ,key=lambda x:x['source'])
def panel_check(r,c,bpe,owner):
 p=r['panel'];a=p['actual'];events=p['events'];ranks=p['ranks'];recs=p['receipts'];req(r['key']==p['key']==c['key']and p['raw_sha']==c['raw_sha']and p['owner_after']==owner['owner']and p['W_after']==owner['W']and r['owner_after']==owner,'actual exact owner/W/tick/update/provider restored')
 frames=[e for e in events if e['stage']=='physical'];ticks=a['physical_ticks'];req(len(frames)==ticks and [e['tick']for e in frames]==list(range(owner['tick']+1,owner['tick']+ticks+1))and all(e['before']==e['tick']-1 for e in frames),'actual physical frames/ticks')
 raw=[e for e in events if e['stage']=='raw_query'];selected=[e for e in events if e['stage']=='selected_query'];prep=[e for e in events if e['stage']=='preparation']
 req(len(raw)==len(selected)==1 and raw[0]['prompt']==c['prompt'] and prep and prep[0]['q']['sha256']==selected[0]['q']['sha256'],'actual source query/prep join')
 count=tensors(events);req(count>0,'actual physical tensor witnesses')
 req(len(ranks)==len(recs)==len(a['raw_decisions']) and 0<len(ranks)<=2 and a['observed_receipt_sha256']==native_sha(recs),'actual native rank/receipt hash inventory')
 vocab=native_sha(list(range(50257)));req(a['observed_vocab_order_sha256']==vocab and a['native_surface_verified']is True,'actual full native vocabulary order/surface')
 decisions=[];surface=[];first=None;terminal=None;distribution=0;extra_windows=0;extra_ticks=0
 for i,(x,y,z)in enumerate(zip(ranks,recs,a['raw_decisions'])):
  req(terminal is None and x['position']==y['position']==z['position']==i and x['prefix']==y['prefix']==decisions and x['target']is None and x['rank']is None and x['nll']is None,'actual no teacher full-vocab prefix')
  b=base64.b64decode(x['score_f32_b64'],validate=True);sc=np.frombuffer(b,dtype='<f4');req(sha(b)==x['score_f32_sha256']and sc.shape==(50257,)and np.isfinite(sc).all()and x['full_vocabulary_count']==y['vocabulary']==z['vocabulary']==50257 and y['vocabulary_sha256']==vocab,'actual full FP32 vocab scores')
  req(x['eventful']==y['eventful']==z['eventful']and y['raw_eos']==z['raw_eos']and y['argmax']==z['argmax'],'actual native decision/raw EOS join')
  ft=[f['tick']for f in frames if not f['prep']and f['position']==i];req(ft==y['physical_frame_ticks'] and ft==list(range(y['tick_before']+1,y['tick_after']+1)),'actual native decoder physical window')
  distribution+=y['tick_after']-y['tick_before'];ws=y['windows'];req(ws and len(ws)<=2 and sum(w['actual_ticks']for w in ws)==len(ft),'actual bounded native recovery windows');extra_windows+=len(ws)-1;extra_ticks+=sum(w['actual_ticks']for w in ws[1:])
  if y['eventful']:
   w=int(np.argmax(sc));req(w==x['winner']==y['argmax']==z['selected']and z['status']=='selected_by_search','actual full-vocab argmax commit')
   reads=[e['read']for e in events if e['stage']=='decoder_component'and e['pos']==i and e['prefix']==decisions]
   match=[q for q in reads if tensor_native_sha(tensor(q),q['shape'],q['dtype'])==x['feature_sha256']];req(match,'actual decoder read exact native feature digest')
   if i==0:first=match[-1]['sha256']
   decisions.append(w)
   if w==EOS:terminal='learned_eos'
   else:surface.append(w)
  else:req(x['winner']is None and y['argmax']is None and z['selected']is None and z['status']=='no_mesh_event','actual eventless no commit');terminal='no_mesh_event'
 if terminal is None:req(len(ranks)==2,'actual bounded token budget');terminal='token_budget'
 req(decisions==a['decision_ids']and surface==a['surface_ids']and len(decisions)==a['decision_count']and a['observed_output'].strip()==bpe.decode(surface).strip()and a['finish_reason']==terminal and a['learned_eos']==(terminal=='learned_eos')and a['eventless_decisions']==sum(not x['eventful']for x in ranks),'actual native surface/termination')
 rec=a['declared_recovery'];req(rec['enabled']and rec['extra_windows_per_silent_token_cap']==1 and rec['extra_windows_used']==extra_windows and rec['extra_ticks_used']==extra_ticks and a['observed_distribution_ticks']==distribution,'actual recovery/tick accounting')
 return dict(ticks=ticks,full_scores=len(ranks),eventful=sum(x['eventful']for x in ranks),first_eventful=ranks[0]['eventful'],first_read_sha=first,tensor_count=count,decisions=decisions,learned_eos=a['learned_eos'])
def signature(p,normalize=False):
 ev=[{k:v for k,v in e.items()if not(normalize and e['stage']=='stimulus_vector'and k=='caller')}for e in p['events']]
 return sha(canon(dict(actual=p['actual'],ranks=p['ranks'],receipts=p['receipts'],events=ev)))
def parity(base,p,c,arm,claimed):
 raw=signature(base)==signature(p);d=[]
 if not raw:
  req(c['kind']=='chronology'and arm in ('v14_observe','v14_locked_experimental_request')and len(base['events'])==len(p['events']),'only preregistered chronology caller exception')
  for i,(a,b)in enumerate(zip(base['events'],p['events'])):
   if a!=b:
    req(a['stage']==b['stage']=='stimulus_vector'and a['caller']!=b['caller']and b['caller'][0]=='vec'and {k:v for k,v in a.items()if k!='caller'}=={k:v for k,v in b.items()if k!='caller'},'no tensor or other event change')
    d.append(dict(event=i,stock_caller=a['caller'],monitor_caller=b['caller']))
  req(d and signature(base,True)==signature(p,True),'actual full raw parity except exact caller')
 q=dict(raw_exact=raw,normalized_exact=raw or bool(d),caller_only_differences=d,raw_bare_sha=signature(base),raw_monitor_sha=signature(p),normalized_sha=signature(p,not raw));req(q==claimed,'independent exact parity matches actual')
 return q
def stamp(owner):return dict(owner_sha=owner['owner'],w_sha=owner['W'],tick=owner['tick'],provider_sha=owner['provider'])
def ledger_row(r):
 q={k:v for k,v in r.items()if k!='receipt_sha'};req(sha(canon(q))==r['receipt_sha'],'actual ledger row hash')
def delivery_check(r,c,stats,owner):
 p=r['panel'];e=r['evidence'];l=r['ledger_receipt'];d=r['delivery'];u=r['uncertainty'];logs=p['source_logs'];st=stamp(owner)
 ledger_row(l);req(e['source']==l['source']==u['source']==c['key']and e['revision']==l['revision']==u['source_revision']==0 and l['raw_sha']==u['source_sha']==c['raw_sha']and e['occurrence_sha']==l['occurrence_sha']==u['occurrence_sha']==c['occurrence_sha'],'actual immutable source evidence/occurrence join')
 req(e['before']==e['after']==l['before']==l['after']==st and e['first_read_sha']==l['first_read_sha']==stats['first_read_sha']and l['eventful']==stats['first_eventful']and l['evidence']=='actual_native'and l['kind']=='free_read','actual same-owner/read feature committed evidence')
 req(l['live_after']['tick']==stats['ticks']+owner['tick']and l['capture_before']['tick']==owner['tick']and all(z['w_sha']==owner['W']and z['provider_sha']==owner['provider']for z in (l['live_after'],l['capture_before'])),'actual in-eval W/provider/tick dose')
 req(l['source_transform']is False and l['detail']['changed']is False and l['output_authority']is False and l['acquisition_claim']is False,'no active experimental native source or output effect')
 arm=r['arm'];expected_effective='stock'if arm=='v14_default'else 'chronology_observe'if c['kind']=='chronology'else 'v11'if arm=='v14_observe'else 'v11_stock_monitor_filter_unqualified'
 req(l['effective'] in (expected_effective,'stock_fallback')and l['detail']['fallback']==(l['effective']=='stock_fallback'),'locked requested filter is only stock monitor or explicit fallback')
 require_evidence=dict(source=c['key'],revision=0,source_sha=c['raw_sha'],occurrence=c['occurrence_sha'],policy=l['policy_sha'],before=st,after=st,observation=sha(canon(p)),first_read_sha=stats['first_read_sha'],physical_sha=e['physical_sha'],eventful=stats['first_eventful'],actual=True,kind='free_read',status=e['scope'])
 req(sha(canon(require_evidence))==e['sha']==l['evidence_sha']and l['scope_status']==e['scope']and e['physical_sha']==l['physical_sha']==d['physical_sha'],'actual immutable full panel evidence digest')
 req(u['deterministic_authority']is False and u['output_authority']is False and u['native_transport']is False and u['uncertainty_calibrated']is False and u['positive_probability_hypotheses']is None and u['proper_score_CAL']is None,'no unsupported uncertainty/probability authority')
 if c['known'] is False:req(u['reason'].startswith('missing_'),'unknown source remains explicit missing authority')
 plans=[z for z in logs if z['stage']=='v11_filter_plan'];fin=[z for z in logs if z['stage']=='v11_physical_receipt'];ref=[z for z in logs if z['stage'] in ('v11_refusal','v11_physical_receipt_refused','chronology_refused')]
 req(all(z['actual_ids']==z['stock_ids']and z['actual_sites']==z['stock_sites']for z in plans)and not any(z['stage']=='chronology_decoder'and z['modified']for z in logs),'no plan or chronology cue transformation')
 for z in plans:
  req(z['source_sha']==c['raw_sha']and all(0<=i<len(c['prompt_ids'])for i in z['stock_sites'])and [c['prompt_ids'][i]for i in z['stock_sites']]==z['stock_ids'],'actual stock occurrences index source BPE')


 # Chronology stock capture is separately witnessed, not a joined V11 occurrence plan.
 if c['kind']=='chronology' and logs:
  req(not plans and not fin and all(z['source']==c['key']and z['source_sha']==c['raw_sha']and z['mode']=='stock'for z in logs),'actual stock chronology source-only capture')
  t=tensors(logs)
  whole=[z for z in logs if z['stage']=='chronology_full_bpe'];req(whole and all(z['exact'] and z['actual_ids']==c['prompt_ids']for z in whole),'actual chronology whole BPE')
  canonical=[z for z in logs if z['stage']=='chronology_canonical'];req(len(canonical)==1 and canonical[0]['exact']and canonical[0]['actual_sha']==c['raw_sha'],'actual chronology canonical source')
  cl=[z for z in logs if z['stage']=='chronology_clause_cleanup'];packet=c['chronology_packet'];expect=[e['standalone_expected_bpe']['ids']for e in (*packet['events'],packet['query'])]
  req(len(cl)==3 and [z['ordinal']for z in cl]==[0,1,2]and [z['actual_ids']for z in cl]==expect,'actual separate event/event/query cleanup BPE')
  cc=[z for z in p['events']if z['stage']=='ca3_cleanup']
  for z in cl:
   req(any(x['q']['sha256']==z['q']['sha256']and x['pole']['sha256']==z['selected']['sha256'] and x['sdr']['sha256']==z['sdr']['sha256'] and x['top_index']==z['row'] for x in cc),'actual chronology native cleanup cap join')
  for z in logs:
   if z['stage']=='chronology_cleanup_unassigned':req(z['match'] is False and any(x['q']['sha256']==z['actual_q']['sha256']for x in cc),'actual unassigned cleanup cap join')
  stock=[z for z in logs if z['stage']=='chronology_decoder_stock'];req(stock and all(any(e['stage']=='decoder_component'and e['q']['sha256']==z['actual']['sha256']for e in p['events'])for z in stock),'actual chronology stock decoder cap join')
  # If no two source-event objects have native authority, explicit refusal is required.
  if not all(z['object_authority']for z in cl[:2]):
   req(any(z['stage']=='chronology_refused'for z in logs)and u['reason']=='missing_actual_protected_event_chronology_and_type_witness','no actual chronology object authority and explicit refusal')
 # Sidecar metadata is not output authority. Independently validate canonical
 # source geometry bytes and diagnostic clauses, but actual native q stays stock.
 sidecars=[z for z in logs if z['stage']=='v11_sidecar'];clauses=[z for z in logs if z['stage']=='v11_actual_clause_diagnostic'];selected_logs=[z for z in logs if z['stage']=='v11_selected']
 actual_q=next(z['q']for z in p['events']if z['stage']=='selected_query')
 for z in sidecars:
  payload=z['payload'];req(z['query_sha']==actual_q['sha256']and z['digest']==sha(canon([c['occurrence_sha'],z['status'],z['query_sha'],sha(canon(payload))])),'actual sidecar digest and unchanged q')
  if payload:
   dr=c['direction'];enc=lambda x:None if x is None else base64.b64encode(x).decode()
   req(c['known'] is True and payload['scheme']=='v7'and payload['direction_sha']==dr.digest and payload['raw_geometry_b64']==enc(dr.raw_geometry_bytes)and payload['unit_direction_b64']==enc(dr.direction_bytes)and payload['property_residual_b64']==enc(dr.property_residual_bytes)and tuple(payload['anchor_sha'])==dr.anchor_sha and payload['property_residual_auto_mixed']is False,'independent exact source-only direction, no native mix')
 for z in clauses:
  q0=z['payload'];req(sha(canon(q0))==z['digest']and q0['source_sha']==c['raw_sha']and q0['preserve_all']and q0['routing_authority']is False,'actual clause diagnostic no routing')
  for cl in q0['clauses']:
   a,b=cl['span'];raw=c['prompt'].encode()[a:b];req(raw.decode()==cl['literal']and sha(raw)==cl['raw_sha'],'actual source clause bytes')
 for z in selected_logs:
  req(z['q_sha']==actual_q['sha256']and z['transport']=='disabled_or_stock','actual no native transport')
 if fin:
  req(len(fin)==1 and len([z for z in logs if z['stage']=='v11_begin'])==1 and fin[0]['cap_verified']is True and d['qualified']is True and l['physical_kind']=='v11_complete_delivered_occurrences','actual complete occurrence receipt only after independent cap join')
  f=fin[0];q=f['payload'];req(f['observation_result']=='observation_disabled','native occurrence proof does not admit learning observation');req(sha(canon(q))==f['physical_sha']==e['physical_sha']and q['raw_sha']==c['raw_sha']and q['source_id']==c['key']and q['source_revision']==0 and q['bpe_receipt']==c['occurrence_sha']and q['evidence']=='native_adapter','actual full source delivery payload hash')
  req(q['output_authority']is False and q['training_authority']is False and q['actual_weights_b64'] is None and q['weight_sha']is None and q['pretemporal_analog_b64']is None and q['tick_before']==owner['tick']and q['tick_after']==owner['tick']+stats['ticks']and q['eventful']==stats['first_eventful'],'actual delivery no weights or teacher/output authority')
  if c['known']is False:req(q['source_status']!='known_source','unknown cannot become known by physical receipt')
  req(q['source_status']==d['source_status'] and q['sidecar_sha']==[z['digest']for z in sidecars] and q['clause_diagnostics']==[z['digest']for z in clauses],'actual source status/sidecar/clause receipt join')
  bq=tensor(actual_q);h=actual_q['sha256'];norm=float(np.linalg.norm(np.frombuffer(bq,dtype='<f4').astype(float)));transport=dict(source_sha=c['raw_sha'],status='disabled_or_stock',base_sha=h,angle=0.,norm=norm,changed=False,direction_sha=None,query=h,matched_sham=h);req(sha(canon(transport))==q['transport_sha'],'actual unchanged stock native transport digest')
  chosen=[z for z in p['events']if z['stage']=='selected_query'];req(len(chosen)==1 and chosen[0]['q']['sha256']==q['delivered_query_sha']==sha(base64.b64decode(q['delivered_query_b64'],validate=True)),'actual selected delivered query hash')
  ps=q['all_filter_plans'];ds=q['all_filter_deliveries'];req(set(ps)==set(ds)=={z['point']for z in plans} and ps and d['plans']==list(ps),'actual complete plan and delivery coverage')
  cap=p['events'];stim=[z for z in cap if z['stage']=='stimulus_vector'and z['caller'][0]=='compute_clause_attractor_poles'];clean=[z for z in cap if z['stage']=='ca3_cleanup'];sdr_hash={z['sdr']['sha256']for z in clean if z['sdr']is not None};native_stim=[z for z in logs if z['stage']=='v11_actual_stimulus'];native_sdr=[z for z in logs if z['stage']=='v11_actual_sdr']
  req(len(stim)==len(native_stim)and all(a['ids']==b['given_ids'] and a['vector']['sha256']==b['vector_sha']and a['tick']==b['tick'] for a,b in zip(stim,native_stim)),'actual independent stimulus/cap hash join')
  for point,x in ps.items():
   y=ds[point];z=next(v for v in plans if v['point']==point);req(x['digest']==z['digest']and all(x[k]==z[k]for k in ('stock_ids','stock_sites','actual_ids','actual_sites','protected_sites','status')),'actual source plan log and payload exact')
   plan_body=dict(point=point,source_sha=c['raw_sha'],receipt_sha=sha(canon(x['g8_receipt'])),**{k:x[k]for k in ('status','stock_ids','stock_sites','actual_ids','actual_sites','protected_sites')})
   req(sha(canon(plan_body))==x['digest']and y['point']==point and y['filter_sha']==x['digest']and y['actual_ids']==x['stock_ids'] and y['actual_sites']==x['stock_sites'] and x['actual_ids']==x['stock_ids']and x['actual_sites']==x['stock_sites']and sha(canon({k:v for k,v in y.items()if k!='digest'}))==y['digest'],'actual stock filter plan and delivered occurrence receipt')
   sr=[a for a in native_stim if a['delivered_ids']==x['actual_ids']];sd=[a for a in native_sdr if a['delivered_ids']==x['actual_ids']and a['sdr_sha']in sdr_hash];req(bool(sr)if point=='fallback_stimulus' else bool(sd) if point=='fallback_sdr'else bool(sr and sd),'actual appropriate stimulus/SDR delivery witness')
   if point=='primary_clause':req(any(z['stage']=='primary_filter'and z['input']==c['prompt_ids']and z['selected']==x['actual_ids']for z in cap),'actual primary filter source delivered ID witness')
  cap_sha=sha(canon(dict(raw=[z for z in cap if z['stage']=='raw_query'],selected=chosen,prep=[z for z in cap if z['stage']=='preparation'],physical=[z for z in cap if z['stage']=='physical'],stimulus=stim,cleanup=clean)))
  req(cap_sha==q['adapter_receipt_sha'],'actual independent cap source/prep/physical delivery receipt hash')
  return dict(qualified=True,source_status=q['source_status'],plans=list(ps),effective=l['effective'],scope=e['scope'],refusals=[z.get('reason')for z in ref])
 expected=sha(canon(dict(fixture=False,source=c['raw_sha'],events=[z for z in p['events']if z['stage']in ('raw_query','selected_query','preparation','physical','stimulus_vector','ca3_cleanup')])))
 req(d['qualified']is False and d['status']=='cap_only_no_occurrence_authority'and l['physical_kind']=='cap_only_not_delivery_authority' and expected==e['physical_sha']and d['reasons']==[z.get('reason')for z in ref]and d['scope']==e['scope'],'actual cap-only no invented occurrence delivery authority')
 return dict(qualified=False,reason=d['reason'],effective=l['effective'],scope=e['scope'],refusals=d['reasons'])
def ledger_check(r,arm,rows,owner,entries,occ,start):
 led=r['ledger'];p=r['policy'];res=r['results'];chain='0'*64;size=0;by={};stages=collections.Counter()
 for i,z in enumerate(led['rows']):
  ledger_row(z);req(z['previous']==chain and z['index']==i,'actual append-only ledger previous/index');chain=z['receipt_sha'];size+=len(canon(z));req(chain not in by,'unique ledger receipt SHA');by[chain]=z;stages[z['stage']]+=1
 req(led['head']==res['ledger_head']==chain and led['bytes']==size and r['owner_after']==owner,'actual complete sidecar chain/head/owner restore')
 req(p['source_count']==56 and p['owner_scope']=='idle'and not any(p[k]for k in ('native_source_filter_qualified','native_passive_writer_qualified','native_active_credit_qualified')) and all(z['enabled']is False for z in p['reserved'].values()),'actual lease idle and all experimental native qualification gates closed')
 req(stages['source_registered']==56 and stages['v7_enrollment']==stages['owner_begin']==stages['owner_end']==stages['actual_source_preflight']==1 and stages['native_source_receipt']==stages['R14_uncertainty_pending']==8 and stages['V12_CAL_refused']==stages['packed_chronology_refused']==1,'actual complete ledger lifecycle counts')
 req(not any(k in stages for k in ('training_admission','training_receipt_refused','packed_chronology_CAL','V12_CAL')),'no teacher/learning/detached activation')
 reg=[z for z in led['rows']if z['stage']=='source_registered']
 for x,y in zip(reg,entries):
  req(all(x[k]==y[k]for k in ('kind','source','revision','raw_sha','source_sha','split'))and x['previous_revision']is None and x['no_reconstructed_source']is True,'actual exact registered source inventory')
 req(r['source_inventory_sha']==sha(canon(entries))and r['source_occurrence_sha']==sha(canon(occ)),'independent complete actual registered source and occurrence inventory hash')
 l=next(z for z in led['rows']if z['stage']=='actual_source_preflight');req(l['occurrences']==[dict(source=o['source'],receipt=o['occurrence_sha'])for o in occ]and l['owner_before']==l['owner_after']==stamp(owner)and l['fixture']is False,'actual exact preflight/no owner mutation')
 en=next(z for z in led['rows']if z['stage']=='v7_enrollment');req(en['qualified']and en['source_ids']==[z['source']for z in start['train_source_enrollment']],'actual isolated train-only enrollment')
 expected={'v14_default':('stock',False,'off','off'),'v14_observe':('observe',True,'off','observe'),'v14_locked_experimental_request':('preserve',True,'residual','packed_detached')}[arm]
 pol=p['policy'];req((pol['source'],pol['sidecar'],pol['learning'],pol['chronology'])==expected,'actual fixed preregistered policy')
 policy_sha=sha(canon(pol));read_policy=sha(canon(dict(source=pol['source'],sidecar=pol['sidecar'],transport=False,weighting=False,chronology=pol['chronology'])))
 req(en['read_policy_sha']==read_policy and led['rows'][0]['stage']=='kernel_created'and led['rows'][0]['policy']==pol and led['rows'][0]['policy_sha']==policy_sha,'actual immutable policy/read identity')
 ends=[z for z in led['rows']if z['stage'] in ('owner_begin','owner_end')];req(ends[0]['stage']=='owner_begin'and ends[1]['stage']=='owner_end'and ends[0]['owner']==ends[1]['owner']==stamp(owner)and ends[0]['fixture']is ends[1]['fixture']is False and ends[1]['native_acquisition_authority']is False and led['rows'][-1]==ends[1],'actual exact lease owner begin/end, no acquisition')
 for z in rows:
  l=z['ledger_receipt'];u=z['uncertainty'];req(by[l['receipt_sha']]==l and l['policy_sha']==read_policy and not l['source_transform'],'actual per-panel ledger receipt exact')
  if l['effective']=='stock_fallback':req(any(q['stage']=='source_read_refused'and q['source']==z['key']and q['discarded_candidate_output']for q in led['rows']),'explicit discarded fallback evidence')
  ur=by[u['receipt_sha']];req(ur['stage']=='R14_uncertainty_pending'and all(ur[k]==v for k,v in u.items()if k!='receipt_sha'),'actual uncertainty receipt exact in hash chain')
 req(res['stock_parity']==len(rows)==8 and res['occurrence_deliveries']==sum(z['delivery']['qualified']for z in rows)and res['cap_only']==sum(not z['delivery']['qualified']for z in rows),'actual full qualified/refusal counts')
 req(res['refusals']==['unregistered_source','registry_live_write','reentrant_owner','stale_lease','foreign_owner_shell'],'actual pinned runner reports all five refusal tests')
 return dict(rows=len(led['rows']),bytes=size,head=chain,stages=dict(stages),source_inventory_sha=r['source_inventory_sha'],source_occurrence_sha=r['source_occurrence_sha'],refusals=res['refusals'],owner_scope=p['owner_scope'],policy=p)
def run(raw,vocab):
 rows,prefix=prefix_read(raw)
 if not rows:return dict(scope='No complete start receipt.',prefix=prefix,completed=[],terminal=None)
 start=rows[0];req(start['stage']=='start'and start['seed']==3677 and tuple(start['arms'])==ARMS and start['teacher_targets']==0 and start['native_gate_activation']is False,'fixed stock-only actual scope')
 pins=json.loads(PIN.read_text());req(start['pins']==pins and all(sha((ROOT/k).read_bytes())==v for k,v in pins.items()),'actual exact pinned 51 donor files')
 owner=start['owner'];req(owner['tick']==owner['updates']==0 and all(not z['instance_override']for g in start['hooks'].values()for z in g.values()),'actual pristine owner and original hooks')
 bpe=ASCII_BPE(vocab);cases,entries,occ=inventory(start,bpe);base={};panels=collections.defaultdict(list);out=collections.defaultdict(list);closed={}
 for r in rows[1:]:
  if r['stage']=='panel':
   arm=r['arm'];req(arm in ARMS and r['key']==list(cases)[len(out[arm])],'exact arm ordered source cases')
   c=cases[r['key']];z=panel_check(r,c,bpe,owner)
   if arm=='stock_bare':base[c['key']]=r['panel']
   else:
    req(c['key']in base,'actual matching bare stock panel');z['parity']=parity(base[c['key']],r['panel'],c,arm,r['parity']);z['delivery']=delivery_check(r,c,z,owner);z['uncertainty_reason']=r['uncertainty']['reason'];panels[arm].append(r)
   out[arm].append(dict(source=c['key'],kind=c['kind'],known=c['known'],category=c['category'],**z))
  elif r['stage']=='arm_terminal':
   arm=r['arm'];req(arm not in closed and len(out[arm])==8,'complete actual arm')
   closed[arm]=ledger_check(r,arm,panels[arm],owner,entries,occ,start)
 terminal=next((r for r in rows if r['stage']=='terminal'),None)
 complete=(terminal is not None and terminal['status']=='COMPLETE_STOCK_PARITY_WITH_EXPLICIT_OCCURRENCE_QUALIFICATION')
 if complete:req(terminal['teacher_updates']==0 and terminal['native_acquisition_claim']is False and terminal['all_gates_locked']and terminal['native_panels']==32 and terminal['stock_parity']==24 and terminal['owner']==owner and len(closed)==3 and all(len(out[a])==8 for a in ARMS),'actual complete stock safety terminal')
 elif terminal:req(terminal['status']=='FAIL'and terminal['native_acquisition_claim']is False,'actual terminal failure preserves negative')
 summaries={}
 for arm,rs in out.items():
  summaries[arm]=dict(n=len(rs),ticks=sum(z['ticks']for z in rs),actual_score_arrays=sum(z['full_scores']for z in rs),eventful=sum(z['eventful']for z in rs),first_eventful=sum(z['first_eventful']for z in rs),tensors=sum(z['tensor_count']for z in rs),raw_exact=sum(z.get('parity',{}).get('raw_exact',False)for z in rs),normalized_exact=sum(z.get('parity',{}).get('normalized_exact',False)for z in rs),caller_differences=sum(len(z.get('parity',{}).get('caller_only_differences',[]))for z in rs),occurrence_deliveries=sum(z.get('delivery',{}).get('qualified',False)for z in rs),cap_only=sum(not z['delivery']['qualified']for z in rs if 'delivery'in z),completed=arm=='stock_bare'and len(rs)==8 or arm in closed)
 return dict(scope='Actual V14 stock-only owner/read receipt safety, no response targets, no learning/experimental native activation. Partial panels distinguished from closed arms.',prefix=prefix,source_pin_sha=sha(PIN.read_bytes()),owner=owner,inventory=dict(registered=len(entries),enrolled=len(start['train_source_enrollment']),held=len(cases),source_inventory_sha=sha(canon(entries)),occurrence_inventory_sha=sha(canon(occ))),completed=complete,arm_summary=summaries,panels=out,ledger=closed,terminal=terminal)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.raw,a.vocab);a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(d['prefix'],d['arm_summary'],d['completed'])
