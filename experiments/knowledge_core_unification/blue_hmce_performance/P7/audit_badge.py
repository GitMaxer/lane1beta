#!/usr/bin/env python3
"""Independent actual named hidden-component / role-transfer audit. No native owner."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,importlib.util,json,math,statistics,struct,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P4=ROOT/'blue_hmce_performance/P4/audit_p4.py';P4_PIN='b81ba5e2b0cbc8c40a007d0c624d341a7cbc65e9d470143415a182b1f5e40e2c'
RUN=ROOT/'blue_hmce_badge_transfer/run_badge_transfer_v2.py';RUN_PIN='65b9db1c582743269b0edeecfbf7cdfba7174d8f6ee60934d364a8879c12ce3c';PINS=json.loads((RUN.parent/'SOURCE_PINS.json').read_text())
VOCAB_PIN='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783';MERGES_PIN='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5';HANDOFF_PIN='feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d'
EOS=50256;ARMS=('stock','geometry','sham');TRANSPORT={'stock':None,'geometry':'adaptive','sham':'sham'}
def req(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
req(sha(P4.read_bytes())==P4_PIN and sha(RUN.read_bytes())==RUN_PIN,'pinned independent helper and G6 native runner')
req(all(sha((ROOT/k).read_bytes())==v for k,v in PINS.items()),'frozen exact G6 source/native pins')
req(sha((ROOT.parents[1]/'ziwago/organism/trainer_handoff.py').read_bytes())==HANDOFF_PIN,'typed native data digest source pin')
sys.path[:0]=[str(ROOT/'blue_hmce_native'),str(ROOT/'blue_hmce_engineering')]
spec=importlib.util.spec_from_file_location('p4_exact_frame',P4);p4=importlib.util.module_from_spec(spec);spec.loader.exec_module(p4)
import compact_v7 as cv
import crossed_v7 as cross
arr=p4.arr;vec=p4.vec;cos=p4.cos

def data_sha_json(v):
 """Independent typed logical digest for JSON-only receipt trees, no torch."""
 def put(h,t,r=b''):h.update(t);h.update(struct.pack('>Q',len(r)));h.update(r)
 def visit(h,x):
  if x is None:put(h,b'n')
  elif type(x)is bool:put(h,b'b',b'1'if x else b'0')
  elif type(x)is int:put(h,b'i',str(x).encode('ascii'))
  elif type(x)is float:put(h,b'f',struct.pack('>d',x))
  elif type(x)is str:put(h,b's',x.encode('utf-8'))
  elif type(x)is list:
   put(h,b'l',struct.pack('>Q',len(x)))
   for e in x:visit(h,e)
  elif type(x)is dict:
   put(h,b'd',struct.pack('>Q',len(x)));keys=[]
   for k in x:
    req(type(k)is str,'JSON receipt string keys');kh=hashlib.sha256();visit(kh,k);keys.append((kh.digest(),k))
   for _,k in sorted(keys):visit(h,k);visit(h,x[k])
  else:raise TypeError('unexpected non-JSON receipt type')
 h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');visit(h,v);return h.hexdigest()
VOCAB_ORDER_SHA=data_sha_json(list(range(50257)))

class BPE:
 def __init__(self,vocab):
  req(sha(vocab.read_bytes())==VOCAB_PIN,'exact local GPT2 vocab source');merge=vocab.with_name('merges.txt');req(sha(merge.read_bytes())==MERGES_PIN,'exact local GPT2 merge pin')
  self.vocab=json.loads(vocab.read_text());self.by={v:k for k,v in self.vocab.items()};req(set(self.by)==set(range(50257)),'complete exact GPT2 vocabulary')
  b=list(range(33,127))+list(range(161,173))+list(range(174,256));c=b.copy();extras=0
  for v in range(256):
   if v not in b:b.append(v);c.append(256+extras);extras+=1
  self.decode_map=dict(zip(map(chr,c),b))
 def piece(self,t):return b''.join(bytes([self.decode_map[ch]])if ch in self.decode_map else ch.encode('utf-8')for ch in self.by[t])
 def decode(self,ids):return b''.join(self.piece(t)for t in ids).decode('utf-8','replace')
 def source(self,ids,raw):
  p=[self.piece(t)for t in ids];req(b''.join(p)==b' '+raw,'actual prompt BPE byte witness');out=[];n=0
  for i,b in enumerate(p):out.append(dict(i=i,id=ids[i],start=n,end=n+len(b)));n+=len(b)
  return out

def jround(x):return json.loads(json.dumps(x))
def prefix_read(path,limit=None):
 size=path.stat().st_size if limit is None else limit;req(0<size<=path.stat().st_size,'actual prefix limit');used=0;h=hashlib.sha256();n=0
 with path.open('rb')as f:
  while used<size:
   l=f.readline(size-used)
   if not l.endswith(b'\n'):break
   used+=len(l);h.update(l);n+=1;yield json.loads(l),None
 yield None,dict(initial_size=size,complete_prefix_bytes=used,complete_prefix_sha256=h.hexdigest(),complete_lines=n,trailing_partial_bytes=size-used)
def overlap_tokens(spans,start,end):return [z for z in spans if z['start']<end+1 and z['end']>start+1]
def direct_inventory(start,bpe):
 req(start['seed']==3501 and start['mode_stage3']is True and start['pins']==PINS and start['direct_source_design']=='named_and_explicit_ref_no_relation_no_badge_value','actual v2 named G6 launch')
 rs=start['cases'];req(len(rs)==32 and len({r['key']for r in rs})==32 and len({tuple(r['prompt_ids'])for r in rs})==32,'exact source/ID inventory')
 expected=[]
 for ref,label in sorted(cv.BADGES.items()):
  name=cross.NAMES[int(ref[1:])];anchor=f'{name} ref {ref}'
  for split,prompt in [('train',f'Reference {anchor}. Report the badge color.'),('train',f'Record {anchor}. Give the badge color.'),('heldout',f'Identify badge color for {anchor}.'),('heldout',f'For {anchor}, state the badge color.')]:expected.append((ref,name,label,split,prompt))
 meta={}
 for i,(r,(ref,name,label,split,prompt))in enumerate(zip(rs,expected)):
  raw=prompt.encode();h=sha(raw);req(r['ref']==ref and r['display_anchor']==name and r['prompt']==prompt and r['raw_sha']==h and r['key']=='badge-direct-named-'+h[:24]and r['split']==split and r['phase']=='B'and r['teacher_provenance']=='arbitrary_supervisor_only','actual named direct entity-only source and arbitrary teacher proof')
  req(r['response']==label and label not in prompt and len(r['response_ids'])==1 and r['response_ids'][0]!=EOS and r['response_ids'][0]not in r['prompt_ids']and bpe.decode(r['response_ids']).strip()==label,'hidden arbitrary label absent in source text and BPE; exact single supervisor token')
  spans=bpe.source(r['prompt_ids'],raw);ni=raw.index(name.encode());ri=raw.index(ref.encode());name_sites=overlap_tokens(spans,ni,ni+len(name));ref_sites=overlap_tokens(spans,ri,ri+len(ref));req(name_sites and ref_sites,'actual literal name and explicit ref BPE span')
  meta[r['key']]=dict(r,direct_template=i%4,name_sites=name_sites,ref_sites=ref_sites,anchor_sites=overlap_tokens(spans,ni,ri+len(ref)))
 train=[r['key']for r in rs if r['split']=='train'];held=[r['key']for r in rs if r['split']=='heldout'];req(len(train)==len(held)==16,'16 independent train/held direct inventory')
 return dict(meta=meta,train=train,held=held)
def relation_inventory(r,known,bpe,all_labels):
 ss=cv.compact_inventory('badge');rows=r['cases'];req(len(rows)==80 and [z['key']for z in rows]==[s.source_id for s in ss],'exact original compact relation source inventory')
 d=cv.DirectionV7(enabled=True,seed=3501);cert=d.enroll([s for s in ss if s.split in ('fit','cal')]);req(cert['qualified']and jround(cert)==r['source_gate'],'pure source-only relation direction enrollment independent of qualified labels')
 meta={};directions={};c=collections.Counter();
 for row,s in zip(rows,ss):
  raw=row['prompt'].encode();f=cross.parse(raw);req(raw==s.raw and sha(raw)==row['raw_sha']==s.digest and f is not None and row['category']==s.category and row['source_split']==s.split and row['template']==f.template and row['split']==('train'if s.split in ('fit','cal')else'heldout'),'frozen exact relation input')
  req(f.property_marker.text(raw)=='badge color','hidden badge query without visible attribute answer');q=f.query_marker.text(raw);p=f.participants[0 if q=='sender'else 1];ref=p.identity.text(raw);is_unknown=s.category=='unknown_ref_geometry';t=row['teacher_provenance'];provided=known.get(ref)if not is_unknown else None
  # Independently derive from actual direct held receipt map; never from teacher map for zero relation.
  if is_unknown:prov='unknown_ref_geometry_only';qualified=False;expected=None;receipt=None;learned=False;independent=False
  elif provided is None:prov='hidden_arbitrary_badge_not_identifiable';qualified=False;expected=None;receipt=None;learned=True;independent=True
  else:prov='independently_qualified_badge_component';qualified=True;expected=provided[0];receipt=provided[1];learned=True;independent=True
  req(t['provenance']==prov and t['response']==expected and t['queried_ref']==ref and t['source_span']is None and t['component_receipt']==receipt and t['requires_learned_rule']==learned and t['requires_independent_component']==independent and row['qualified_prior']==qualified,'relation teacher provenance ONLY actual direct held component or no target')
  # Stage3 deliberately supplies supervisor labels for all known refs, explicitly separate from qualified prior.
  target=cv.BADGES[ref]if all_labels and not is_unknown else expected
  req(row['response']==target,'zero transfer no unsupported teacher or stage3 explicit supervisor')
  bpe.source(row['prompt_ids'],raw)
  if target is None:req(row['response_ids']==[],'unknown/unqualified no target IDs')
  else:req(target not in row['prompt']and len(row['response_ids'])==1 and row['response_ids'][0]not in row['prompt_ids']and bpe.decode(row['response_ids']).strip()==target,'arbitrary relation target hidden from actual input bytes/tokens')
  participants=tuple((p.identity.text(raw),p.measurement.text(raw),p.kind.text(raw),p.texture.text(raw),p.name.text(raw))for p in f.participants);meta[s.source_id]=dict(row,query=q,queried_ref=ref,participants=participants,context=f.situation.text(raw),target_provenance=prov,component_receipt=receipt,supervised_stage3=bool(all_labels and target is not None),target_id=None if target is None else row['response_ids'][0])
  dr=d.direction(raw);req((dr.direction is None)==is_unknown,'source-only V7 direction independent of component qualification');directions[s.source_id]=dr;c[(row['split'],row['category'],qualified,target is not None)]+=1
 return dict(meta=meta,directions=directions,train=[s.source_id for s in ss if s.split in ('fit','cal')],held=[s.source_id for s in ss if s.split=='heldout'],coverage=[dict(split=k[0],category=k[1],qualified_prior=k[2],target_present=k[3],n=v)for k,v in sorted(c.items())])

def exact_arr(x,y,m):req(x['sha256']==y['sha256']and np.array_equal(arr(x),arr(y)),m)
def one(es,st):
 z=[r for r in es if r['stage']==st];req(len(z)==1,'one actual '+st);return z[0]
def no_context(r):return {k:v for k,v in r.items()if k not in ('arm','phase')}
def score(rank):
 b=base64.b64decode(rank['score_f32_b64'],validate=True);req(sha(b)==rank['score_f32_sha256'],'actual native full score digest');x=np.frombuffer(b,dtype='<f4');req(x.shape==(50257,)and rank['full_vocabulary_count']==50257 and np.isfinite(x).all(),'actual 50257 finite scores')
 if rank['eventful']:req(int(x.argmax())==rank['winner'],'actual native full-vocab argmax')
 return x.astype(float)
def source_filter(meta,events,training=False):
 fs=[e for e in events if e['stage']=='primary_filter'];req(bool(fs),'actual primary filter source clauses');input_ids=meta['prompt_ids'];idx=[];clauses=[];cursor=0
 st=[e for e in events if e['stage']=='stimulus_vector'];full=[x for x in st if x['ids']==input_ids];req(training or bool(full),'actual full source stimulus vector witness')
 # Native clause parser may split on punctuation. Map each actual filter-input
 # token to the original source in left-to-right order, then its actual selected
 # subsequence to those exact source sites; excluded punctuation is not invented.
 for f in fs:
  local=[]
  for token in f['input']:
   while cursor<len(input_ids)and input_ids[cursor]!=token:cursor+=1
   req(cursor<len(input_ids),'actual clause filter input source subsequence');local.append(cursor);cursor+=1
  selected=[];j=0
  for token in f['selected']:
   while j<len(local)and input_ids[local[j]]!=token:j+=1
   req(j<len(local),'actual selected sensor IDs stable clause subsequence');selected.append(local[j]);j+=1
  req(any(x['ids']==f['selected']for x in st),'actual filtered clause stimulus vector witness');idx+=selected
  clauses.append(dict(input_sites=local,selected_sites=selected,selected_ids=f['selected'],filtered_stim_sha=next(x['vector']['sha256']for x in st if x['ids']==f['selected'])))
 z=dict(prompt_filter_ids=[input_ids[i]for i in idx],selected_sites=idx,full_prompt_source_stim_sha=full[0]['vector']['sha256']if full else None,clauses=clauses)
 for k in ('name_sites','ref_sites','anchor_sites'):
  if k in meta:z[k]=dict(total=len(meta[k]),survived=sum(x['i']in idx for x in meta[k]),ids=[x['id']for x in meta[k]],selected_ids=[x['id']for x in meta[k]if x['i']in idx])
 return z

def transport(begin,sel,mode,q,poles,events,dr=None):
 cl=[f for f in events if f['stage']=='ca3_cleanup'];raw=vec(arr(cl[0]['q']))if cl else None
 for x in cl:arr(x['q']);arr(x['pole'])
 if begin is None:
  req(mode is None,'direct no role geometry');post=None
 else:
  post=sel['post_transport'];req(dr is not None,'source-only direction receipt')
 if post is None:
  req(mode is None or dr.direction is None or len(poles)!=1,'actual qualified singleton transport cannot silently vanish')
  return dict(qualified=False,status='not_requested'if mode is None else 'source_abstained_or_multi_pole',base=vec(arr(q)),returned=vec(arr(q)),base_sha=q['sha256'],returned_sha=q['sha256'],cleanup_raw=raw,angle=0.)
 req(dr.direction is not None and mode in ('adaptive','sham')and len(poles)==1,'actual qualified singleton source transport')
 exact_arr(post['actual'],q,'actual post cue returns to native prepare');exact_arr(post['actual'],poles[0],'actual post singleton pole');req(post['native_selected_indices']==sel['indices'],'actual selected native index')
 x=arr(post['base']);y=arr(post['actual']);n=float(np.linalg.norm(x));nn=float(np.linalg.norm(y));z=x/n;u=y/nn;ang=math.acos(np.clip(float(z@u),-1,1));ctl=post['control'];req(abs(ang-.25)<2e-6 and abs(nn/n-1)<2e-6 and abs(ang-ctl['actual_angle'])<1e-8 and abs(n-ctl['norm_before'])<1e-8 and abs(nn-ctl['norm_after'])<1e-8,'actual fixed .25 geodesic norm/angle')
 d=dr.direction.astype(float);td=d-(d@z)*z;ta=u-(u@z)*z;dot=cos(td,ta);req(dot is not None and (dot>1-2e-6 if mode=='adaptive'else abs(dot)<2e-6),'actual source/adaptive or orthogonal sham tangent')
 return dict(qualified=True,status='qualified',mode=mode,base=vec(x),returned=vec(y),base_sha=post['base']['sha256'],returned_sha=post['actual']['sha256'],cleanup_raw=raw,angle=ang,norm_ratio=nn/n,tangent_cos=dot,base_matches_cleanup=any(x['pole']['sha256']==post['base']['sha256']for x in cl))
def check_begin(row,meta,dr):
 req(row['source']==meta['key']and row['raw_sha']==meta['raw_sha']and row['prompt_ids']==meta['prompt_ids']and row['split']==meta['split']and row['grammar_parsed'],'actual exact relation source begin')
 req(row['relation_key']==repr(cv.gate_key(meta['prompt'].encode())) and row['direction_receipt']==dr.digest and row['direction_status']==dr.status and tuple(row['anchor_sha'])==dr.anchor_sha,'actual source-only route/direction receipt independent of teacher')
 if dr.direction is None:req(row['direction']is None,'unknown ref no conditioned direction')
 else:req(row['direction']['sha256']==sha(dr.direction_bytes)and np.array_equal(arr(row['direction']),dr.direction.astype(float)),'actual direction bytes exact')

def free_panel(r,meta,bpe,pending=None,dr=None,mode=None):
 es=r['events'];key=r['key'];req(key==meta['key']and r['split']==meta['split'],'actual free source identity/split')
 # Direct source scope disabled, or exact relation source provenance closure.
 if pending is None:req(r['geometry']==[],'actual direct entity-only query no relation geometry');begin=selg=None
 else:
  req(r['geometry']==[no_context(pending['begin']),no_context(pending['selected'])],'actual free source local/outer geometry join');begin=pending['begin'];selg=pending['selected'];req(not begin['train'],'actual held-only free source')
 raw=one(es,'raw_query');sel=one(es,'selected_query');pr=one(es,'preparation');req(raw['prompt']==meta['prompt']and sha(raw['prompt'].encode())==meta['raw_sha'],'actual free input source digest');exact_arr(sel['q'],pr['q'],'actual returned q joins physical preparation')
 if selg is not None:req(selg['indices']==sel['indices'],'actual returned row index source witness')
 t=transport(begin,selg,mode,sel['q'],sel['poles'],es,dr);t['raw_query']=vec(arr(raw['vector']));flt=source_filter(meta,es)
 fs=[p4.frame(e)for e in es if e['stage']=='physical'];ticks=[e['tick']for e in fs];req(bool(fs)and ticks==list(range(ticks[0],ticks[0]+len(ticks)))and r['actual']['physical_ticks']==len(fs),'actual contiguous free physical ticks')
 pre=[f for f in fs if f['prep']];pre_raw=[f for f in es if f['stage']=='physical'and f['prep']];req(bool(sel['poles'])and len(pre)==len(sel['poles'])+1,'actual physical prefill per selected clause pole plus motor');q=np.asarray(t['returned']);poles=[arr(x)for x in sel['poles']];expected_drive=[q,*poles[1:],np.roll(poles[-1],1)];expected_drive=[x/np.linalg.norm(x)for x in expected_drive];inp=[arr(x['input'])for x in pre_raw];err=[float(abs(x-y).max())for x,y in zip(inp,expected_drive)];req(max(err)<2e-6,'actual selected multi-pole q sequence and rolled last pole enter physical prefill');t['physical_first']=vec(inp[0]);t['physical_prep_errors']=err;t['actual_pole_count']=len(poles)
 receipt=r['receipts'];ranks=r['ranks'];actual=r['actual'];req(len(receipt)==len(ranks)==len(actual['raw_decisions'])==actual['decision_count']and 1<=len(receipt)<=2,'actual native receipt/rank/decision count')
 req(data_sha_json(receipt)==actual['observed_receipt_sha256']and actual['observed_vocab_order_sha256']==VOCAB_ORDER_SHA and actual['native_surface_verified']is True,'independent typed actual native receipt + full vocabulary order digest')
 expected=list(meta['response_ids'])+[EOS]if meta['response']is not None else[];req(r['expected']==(expected if expected else None),'actual expected hidden teacher only when supported')
 chosen=[];terminal=None;rows=[];distribution_ticks=0;extra_windows=0;extra_ticks=0
 for pos,(rc,rk,dec)in enumerate(zip(receipt,ranks,actual['raw_decisions'])):
  req(terminal is None and rc['position']==rk['position']==dec['position']==pos and rc['prefix']==rk['prefix']==chosen and rc['vocabulary']==dec['vocabulary']==50257 and rc['vocabulary_sha256']==VOCAB_ORDER_SHA,'actual observed free prefix and ordered full vocabulary')
  x=score(rk);event=bool(rc['eventful']);req(event==bool(rk['eventful'])==bool(dec['eventful'])and rc['argmax']==dec['argmax'] and rc['raw_eos']==dec['raw_eos'],'actual rank/raw-decision/prefix proof')
  target=expected[pos]if expected and pos<len(expected)and chosen==expected[:pos]else None;req(rk['target']==target,'hidden target only on actual correct generated prefix; absent unsupported')
  frames=[f for f in fs if not f['prep']and f['position']==pos];ft=[f['tick']for f in frames];req(ft==rc['physical_frame_ticks']==list(range(rc['tick_before']+1,rc['tick_after']+1)),'actual contiguous decoder ticks')
  wins=rc['windows'];req(bool(wins)and len(wins)<=2 and [t for w in wins for t in w['frame_ticks']]==ft and rc['frame_ticks']==wins[-1]['frame_ticks'],'actual native decoder final window and recovery frames')
  req(all(w['actual_ticks']==len(w['frame_ticks'])and w['frame_ticks']==list(range(w['tick_before']+1,w['tick_after']+1))for w in wins),'actual recovery window clocks')
  distribution_ticks+=len(ft);extra_windows+=len(wins)-1;extra_ticks+=sum(w['actual_ticks']for w in wins[1:]);
  if event:
   req(int(x.argmax())==rk['winner']==rc['argmax']==dec['selected']and rc['status']=='decoder_event_available'and dec['status']=='selected_by_search','actual full-vocab native eventful commit')
   chosen.append(int(rk['winner']));
   if chosen[-1]==EOS:terminal='learned_eos'
  else:
   req(dec['selected']is None and rc['status']==dec['status']=='no_mesh_event','actual eventless terminal, no fabricated token');terminal='no_mesh_event'
  comp=[c for c in es if c['stage']=='decoder_component'and c['pos']==pos];rd=None
  if comp:
   req(len(comp)==1,'one actual decoder read component');rd=arr(comp[0]['read']);read=dict(sha=comp[0]['read']['sha256'],norm=float(np.linalg.norm(rd)),decoder_q_sha=comp[0]['q']['sha256'],decoder_q=vec(arr(comp[0]['q'])),presented_sha=comp[0]['presented']['sha256'],presented=vec(arr(comp[0]['presented'])))
  else:read=None
  rows.append(dict(position=pos,score_sha=rk['score_f32_sha256'],feature_sha=rk['feature_sha256'],eventful=event,winner=rc['argmax']if event else None,target=target,rank=rk.get('rank')if target is not None else None,score_norm=float(np.linalg.norm(x)),target_score=float(x[target])if target is not None else None,eos_score=float(x[EOS]),read=read,actual_ticks=len(ft),windows=len(wins)))
 if terminal is None:req(len(receipt)==2,'actual free token budget');terminal='token_budget'
 surface=[t for t in chosen if t!=EOS];decode=bpe.decode(surface).strip();req(chosen==actual['decision_ids']and surface==actual['surface_ids']and decode==actual['observed_output'].strip()and actual['finish_reason']==terminal and bool(actual['learned_eos'])==(terminal=='learned_eos')and bool(actual['immediate_eos'])==(chosen==[EOS]),'independent actual native generated surface/EOS')
 req(actual['eventless_decisions']==sum(not z['eventful']for z in rows)and actual['observed_distribution_ticks']==distribution_ticks,'actual physical read availability count');rr=actual['declared_recovery'];req(rr['extra_windows_used']==extra_windows and rr['extra_ticks_used']==extra_ticks and rr['executed']==bool(extra_windows),'actual declared recovery clocks')
 exact=(chosen==expected and terminal=='learned_eos'and not actual['eventless_decisions']and decode==meta['response'])if expected else None;req(exact==r['exact'],'actual exact hidden answer plus learned EOS (not immediate EOS)')
 first=rows[0];de=[f for f in fs if not f['prep']and f['position']==0];initial=[f for f in de if f['tick']in receipt[0]['windows'][0]['frame_ticks']]
 return dict(key=key,tag=r['tag'],split=r['split'],category=meta.get('category','direct'),direct_template=meta.get('direct_template'),ref=meta.get('ref',meta.get('queried_ref')),qualified_prior=meta.get('qualified_prior'),teacher_provenance=meta.get('target_provenance',meta.get('teacher_provenance')),response=meta['response'],response_ids=meta['response_ids'],expected=expected,decision_ids=chosen,exact=exact,first_eventful=first['eventful'],first_correct=bool(expected and first['eventful']and first['winner']==expected[0]),learned_eos=bool(actual['learned_eos']),immediate_eos=bool(actual['immediate_eos']),eventless_decisions=actual['eventless_decisions'],native_receipt_sha=actual['observed_receipt_sha256'],owner_after=r['owner_after'],W_after=r['W_after'],clock_before=ticks[0]-1,clock_after=ticks[-1],ticks=len(fs),filter=flt,transport=t,scores=rows,frames=fs,prep=p4.agg(pre),decoder_initial=p4.agg(initial),decoder_all=p4.agg(de),indices=sel['indices'],poles=[dict(sha=x['sha256'],vector=vec(arr(x)))for x in sel['poles']])

def direct_criteria(direct,base,after):
 known={};detail={}
 for ref in sorted(cv.BADGES):
  keys=[k for k in direct['held']if direct['meta'][k]['ref']==ref];req(len(keys)==2 and all(k in base and k in after for k in keys),'two independently observed held direct receipts per ref')
  z=[after[k]for k in keys];b=[base[k]for k in keys];passed=all(v['exact']is True and not v['eventless_decisions']and v['learned_eos']for v in z)and all(v['exact']is False and v['first_eventful']for v in b)
  body=[dict(raw_sha=direct['meta'][k]['raw_sha'],native_receipt=v['native_receipt_sha'],owner=v['owner_after'],actual=v['decision_ids'])for k,v in zip(keys,z)];receipt=sha(json.dumps(body,sort_keys=True).encode())
  if passed:known[ref]=(direct['meta'][keys[0]]['response'],receipt)
  detail[ref]=dict(passed=passed,held=[dict(source=k,exact=v['exact'],pristine_exact=pr['exact'],eventful=v['first_eventful'],decision_ids=v['decision_ids'],receipt_sha=v['native_receipt_sha'])for k,v,pr in zip(keys,z,b)],qualified_component_receipt=receipt if passed else None)
 return known,detail

def direct_separation(rows,direct):
 # Independent held template pair differs only literal entity anchor; don't claim cause from cosine.
 groups=collections.defaultdict(list)
 for i,k in enumerate(direct['held']):
  if k in rows:groups[i%2].append(rows[k])
 out=[]
 for template,z in groups.items():
  for i,a0 in enumerate(z):
   for b0 in z[i+1:]:
    x=np.asarray(a0['transport']['raw_query']);y=np.asarray(b0['transport']['raw_query']);u=np.asarray(a0['transport']['returned']);v=np.asarray(b0['transport']['returned']);out.append(dict(template=template,refs=[a0['ref'],b0['ref']],raw_query_cos=cos(x,y),selected_q_cos=cos(u,v)))
 def summ(k):
  vals=[r[k]for r in out];return dict(n=len(vals),below_985=sum(x<.985 for x in vals),min=min(vals)if vals else None,median=float(statistics.median(vals))if vals else None,max=max(vals)if vals else None)
 refs=[x for x in rows.values()];cov={k:dict(n=len(refs),all_survived=sum(x['filter'][k]['survived']==x['filter'][k]['total']for x in refs),any_survived=sum(x['filter'][k]['survived']>0 for x in refs))for k in ('name_sites','ref_sites','anchor_sites')}
 return dict(source_anchor_filter=cov,pairs=out,raw_query=summ('raw_query_cos'),selected_q=summ('selected_q_cos'))

class Training:
 def __init__(self,meta,train,*,mode='direct',base_tick=0,wave_start=0,prior_rows=None):
  self.meta=meta;self.train=train;self.mode=mode;self.base_tick=base_tick;self.wave_start=wave_start;self.width=32 if mode=='direct' else 48;self.preps={};self.writers=[];self.writes=[];self.waves=[];self.summaries=[];self.rows=[dict(refs=set(z['refs']),teacher_ids=set(z['teacher_ids']),sources=set(z['sources']))for z in (prior_rows or [])];self.bank_discontinuities=[];self.W_discontinuities=[]
 def schedule(self,wave):
  if self.mode=='direct':return [self.train[(i*5+wave*3+7*j)%16]for j in range(2)for i in range(16)]
  w=wave-self.wave_start;return [self.train[(i*13+7*w)%48]for i in range(48)]
 def offset(self,wave,lesson):return self.base_tick+(wave-self.wave_start-1)*self.width*10+lesson*10
 def train_query(self,r,pending=None,dr=None,transport_mode=None):
  w=r['wave'];i=r['lesson'];key=r['key'];req(w>self.wave_start and 0<=i<self.width and key==self.schedule(w)[i]and i==len([q for q in self.preps if q[0]==w]),'actual sealed direct/relational train schedule')
  m=self.meta[key];req(r['source_ids']==m['prompt_ids'],'actual train source IDs');es=r['events'];begin=sel=None
  if self.mode=='direct':req(pending is None and transport_mode is None,'direct entity acquisition no source role transport')
  else:req(pending is not None and pending['begin']['source']==key and pending['begin']['train'],'actual relational train source join');begin=pending['begin'];sel=pending['selected'];req(sel['indices']==r['indices'],'actual returned training row index')
  t=transport(begin,sel,transport_mode,r['q'],r['poles'],es,dr);flt=source_filter(m,es,training=True)
  fs=[p4.frame(e)for e in es if e['stage']=='physical'];rawfs=[e for e in es if e['stage']=='physical'];off=self.offset(w,i);req(len(fs)==2 and [x['tick']for x in fs]==[off+1,off+2],'actual two physical training prep ticks')
  q=np.asarray(t['returned']);q=q/np.linalg.norm(q);inp=[arr(x['input'])for x in rawfs];req(max(float(abs(inp[0]-q).max()),float(abs(inp[1]-np.roll(q,1)).max()))<2e-6,'actual physical train returned q/roll')
  self.preps[w,i]=dict(wave=w,lesson=i,key=key,query_sha=r['q']['sha256'],raw_sha=r['q_raw']['sha256'],transport=t,filter=flt,indices=r['indices'],physical_ticks=[x['tick']for x in fs])
 def writer(self,r):
  j=len(self.writers);w=self.wave_start+j//(self.width*2)+1;i=(j%(self.width*2))//2;pos=j%2;key=self.schedule(w)[i];x=r['receipt'];m=self.meta[key];off=self.offset(w,i)
  req(r['wave']==w and r['lesson_id']==x['lesson_id']==f'wave{w}-{i}-{key}'and x['position']==pos and (w,i)in self.preps,'actual native teacher position join')
  req(x['target']==(m['response_ids'][0]if pos==0 else EOS),'actual hidden supervisor token then EOS only in training')
  req(x['ticks']==list(range(off+3+pos*4,off+7+pos*4)),'actual native writer tick dose')
  z={k:x[k]for k in ('w_applied','actual_applied_norm','temporal_applied','mesh_applied','w_before','w_after','matrix_before','matrix_after','scored','ticks','target','loss_status')};req(all(math.isfinite(z[k])and z[k]>=0 for k in ('w_applied','actual_applied_norm','temporal_applied','mesh_applied')),'actual finite native update norms')
  if self.writers and self.writers[-1]['w_after']!=x['w_before']:self.W_discontinuities.append(dict(wave=w,lesson=i,position=pos,previous=self.writers[-1]['w_after'],current=x['w_before']))
  self.writers.append(dict(wave=w,lesson=i,position=pos,key=key,**z))
 def ca3_write(self,r):
  j=len(self.writes);w=self.wave_start+j//self.width+1;i=j%self.width;key=self.schedule(w)[i];m=self.meta[key];q=arr(r['q']);arr(r['pole_after']);arr(r['sdr_after']);
  req(r['wave']==w and r['lesson']==i and r['key']==key and (w,i)in self.preps,'actual CA3 write source schedule join')
  req(r['response_content_ids']==m['response_ids']and all(t in m['prompt_ids']for t in r['stimulus_ids']),'actual hidden supervisor label after native read; stimulus IDs source-only')
  req(r['n_before']==len(self.rows) and r['n_after']in (len(self.rows),len(self.rows)+1) and 0<=r['selected']<r['n_after'],'actual native row append/merge inventory')
  if r['n_after']>len(self.rows):req(r['selected']==len(self.rows),'new native pole index');self.rows.append(dict(refs=set(),teacher_ids=set(),sources=set()))
  row=self.rows[r['selected']];ref=m.get('ref',m.get('queried_ref'));old=row['teacher_ids'].copy();row['refs'].add(ref);row['teacher_ids'].add(m['response_ids'][0]);row['sources'].add(key)
  if self.writes and self.writes[-1]['bank_after']!=r['bank_before']:self.bank_discontinuities.append(dict(wave=w,lesson=i,previous=self.writes[-1]['bank_after'],current=r['bank_before']))
  base=np.asarray(self.preps[w,i]['transport']['returned']);self.writes.append(dict(wave=w,lesson=i,key=key,ref=ref,row=r['selected'],new=r['n_after']>r['n_before'],query_sha=r['q']['sha256'],prepared_query_sha=self.preps[w,i]['query_sha'],same_prepared_q=r['q']['sha256']==self.preps[w,i]['query_sha'],prepared_writer_L2=float(np.linalg.norm(base-q)),prepared_writer_cos=cos(base,q),actual_teacher=m['response_ids'][0],new_cross_teacher_conflict=bool(old and m['response_ids'][0]not in old),bank_before=r['bank_before'],bank_after=r['bank_after'],pole_after_sha=r['pole_after']['sha256'],sdr_after_sha=r['sdr_after']['sha256'],stimulus_ids=r['stimulus_ids']))
 def wave_done(self,r):
  w=self.wave_start+len(self.waves)+1;off=self.offset(w,0);ws=[z for z in self.writers if z['wave']==w];prs=[z for z in self.preps if z[0]==w];wr=[z for z in self.writes if z['wave']==w];req(r['wave']==w and r['lessons']==self.schedule(w)and r['start_tick']==off and r['end_tick']==off+self.width*10 and r['physical_ticks']==self.width*10 and len(prs)==len(wr)==self.width and len(ws)==self.width*2,'actual native train wave complete physical/source/writer dose')
  req(r['scored']==sum(z['scored']for z in ws)and r['eventless']==self.width*2-r['scored'],'actual teacher-position score/eventless count')
  self.waves.append(dict(wave=w,lessons=self.width,physical_ticks=r['physical_ticks'],scored=r['scored'],eventless=r['eventless'],start_tick=r['start_tick'],end_tick=r['end_tick'],W_applied=sum(z['w_applied']for z in ws),mesh_encoder_applied=sum(z['actual_applied_norm']for z in ws),temporal_applied=sum(z['temporal_applied']for z in ws),mesh_applied=sum(z['mesh_applied']for z in ws),writer_first_W_sha=ws[0]['w_before'],writer_last_W_sha=ws[-1]['w_after']))
 def wave_summary(self,r):
  w=self.wave_start+len(self.summaries)+1;wr=[z for z in self.writes if z['wave']==w];req(r['wave']==w and r['preps']==r['memory']==r['writes']==self.width and len(wr)==self.width and r['new']==sum(z['new']for z in wr)and r['merged']==self.width-r['new']and r['final_poles']==len(self.rows),'actual native preparation/memory/CA3 row counts')
  self.summaries.append(dict(wave=w,new=r['new'],merged=r['merged'],final_poles=r['final_poles'],trace_statuses=r['trace_statuses']))
 def summary(self):
  tr=self.waves;qu=[z['transport']for z in self.preps.values()if z['transport']['qualified']];return dict(waves=tr,wave_summaries=self.summaries,preparations=len(self.preps),writers=len(self.writers),native_CA3_writes=len(self.writes),completed_train_ticks=sum(z['physical_ticks']for z in tr),completed_lessons=sum(z['lessons']for z in tr),W_applied=sum(z['W_applied']for z in tr),mesh_encoder_applied=sum(z['mesh_encoder_applied']for z in tr),temporal_applied=sum(z['temporal_applied']for z in tr),scored=sum(z['scored']for z in tr),rows=len(self.rows),cross_ref_rows=sum(len(z['refs'])>1 for z in self.rows),cross_teacher_rows=sum(len(z['teacher_ids'])>1 for z in self.rows),same_prepared_q=sum(z['same_prepared_q']for z in self.writes),max_prepared_writer_L2=max((z['prepared_writer_L2']for z in self.writes),default=0.),bank_discontinuities=self.bank_discontinuities,writer_W_discontinuities=self.W_discontinuities,transport_qualified=len(qu),transport_base_cleanup_matches=sum(z['base_matches_cleanup']for z in qu))
 def records(self):return dict(preps=list(self.preps.values()),writer_positions=self.writers,native_CA3_writes=self.writes,rows=[{k:sorted(v)for k,v in z.items()}for z in self.rows])

def simple_summary(rows):
 g=collections.defaultdict(list)
 for r in rows.values():g[r['category']].append(r)
 return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),first_correct=sum(z['first_correct']for z in v),eventful=sum(z['first_eventful']for z in v),ticks=sum(z['ticks']for z in v))for k,v in g.items()}
def arm_name(r,phase):req(r['phase']==phase and r['arm']in ARMS,'actual stage arm context');return r['arm']
def source_event(active,pending,row,meta,directions):
 if row['stage']=='hmce_begin':
  req(active is None and pending is None,'unjoined relation source scope');check_begin(row,meta[row['source']],directions[row['source']]);return dict(begin=row),None
 req(active is not None and row['source']==active['begin']['source']and row['arm']==active['begin']['arm']and row['phase']==active['begin']['phase'],'actual source closure');active['selected']=row;return None,active
def same_owner_panel(z,owner,W,tick):req(z['owner_after']==owner and z['W_after']==W and z['clock_before']==tick,'actual same native owner/W/clock free read')

def load(path,bpe,limit=None):
 start=None;direct=None;direct_train=None;baseline={};blocks=collections.defaultdict(dict);gates=[];known={};acquired=None;zero_inv=None;zero_rows=collections.defaultdict(dict);zero_complete=[];zero_terminals={};rel_inv=None;stage_arms={};stage_complete=[];current=None;active=None;pending=None;terminal=None;counts=collections.Counter();prefix=None
 for r,info in prefix_read(path,limit):
  if r is None:prefix=info;break
  st=r['stage'];counts[st]+=1
  if st=='start':req(start is None,'single actual G6 start');start=r;direct=direct_inventory(r,bpe);direct_train=Training(direct['meta'],direct['train']);continue
  req(start is not None,'source before any actual receipt')
  if st=='direct_gate':
   b=len(gates)+1;rr=blocks[b];req(r['block']==b and r['lessons']==96*b and r['tick']==960*b and b<=3 and len(baseline)==len(rr)==16 and len(direct_train.waves)==len(direct_train.summaries)==3*b,'actual fixed direct acquisition stop/check schedule')
   req(not gates or len(known)<4,'no training beyond qualified direct early stop')
   known,detail=direct_criteria(direct,baseline,rr);req(r['qualified_refs']==sorted(known)and r['detail']==detail,'actual independent qualified prior map receipt from two held direct')
   for z in rr.values():same_owner_panel(z,r['owner'],r['W'],r['tick'])
   gates.append(dict(block=b,lessons=r['lessons'],tick=r['tick'],qualified_refs=sorted(known),detail=detail,owner=r['owner'],W=r['W']));continue
  if st=='zero_relation_inventory':
   req(acquired is None and gates and (len(known)>=4 or gates[-1]['block']==3),'actual direct stop before no-relation transfer');last=gates[-1];req(r['owner']==last['owner']and r['W']==last['W']and r['tick']==last['tick']and r['qualified_refs']==sorted(known),'actual acquired direct owner/map witness')
   acquired=dict(owner=r['owner'],W=r['W'],tick=r['tick'],wave=len(direct_train.waves));zero_inv=relation_inventory(r,known,bpe,False);req(r['qualified_held']==sum(zero_inv['meta'][k]['qualified_prior']for k in zero_inv['held']),'actual qualified held relation denominator');continue
  if st=='relation_train_inventory':
   req(start['mode_stage3']and bool(known)and zero_complete==list(ARMS)and rel_inv is None and r['qualified_prior_refs']==sorted(known),'optional relation training only after qualified prior + all zero arms');rel_inv=relation_inventory(r,known,bpe,True);continue
  if st in ('hmce_begin','hmce_selected'):
   phase=r['phase'];name=arm_name(r,phase)
   if phase=='zero_relation':req(zero_inv is not None and rel_inv is None and name==ARMS[len(zero_complete)]and not (st=='hmce_begin'and r['train']),'actual zero-transfer relation read only');inv=zero_inv
   else:
    req(phase=='relation_train'and rel_inv is not None and name==ARMS[len(stage_complete)],'actual stage3 ordered arm');inv=rel_inv
    if current is None:
     req(st=='hmce_begin'and r['train'],'actual stage3 begins native relation lesson');current=dict(name=name,training=Training(rel_inv['meta'],rel_inv['train'],mode='relation',base_tick=acquired['tick'],wave_start=acquired['wave'],prior_rows=direct_train.rows),post={},ret={},terminal=None,restored=None)
    req(current['name']==name,'one actual stage3 arm')
   active,pending=source_event(active,pending,r,inv['meta'],inv['directions']);continue
  if st=='panel':
   tag=r['tag'];key=r['key']
   if tag.startswith('direct-')and tag!='direct-retention':
    req(acquired is None and pending is None and key in direct['held'],'direct entity held only, no relation scope');z=free_panel(r,direct['meta'][key],bpe)
    if tag=='direct-pristine':
     req(not direct_train.waves and key==direct['held'][len(baseline)],'actual pristine held source order');same_owner_panel(z,start['owner'],start['W'],0);baseline[key]=z
    else:
     b=int(tag.rsplit('-',1)[1]);rr=blocks[b];req(b==len(gates)+1 and len(direct_train.waves)==3*b and key==direct['held'][len(rr)],'actual direct post-block held source order')
     if rr:same_owner_panel(z,next(iter(rr.values()))['owner_after'],next(iter(rr.values()))['W_after'],960*b)
     else:req(z['clock_before']==960*b,'actual direct acquired block clock')
     rr[key]=z
   elif tag=='zero-relation':
    name=arm_name(r,'zero_relation');req(zero_inv is not None and name==ARMS[len(zero_complete)]and pending is not None and pending['begin']['source']==key and key==zero_inv['held'][len(zero_rows[name])],'actual zero held source order')
    z=free_panel(r,zero_inv['meta'][key],bpe,pending,zero_inv['directions'][key],TRANSPORT[name]);pending=None;same_owner_panel(z,acquired['owner'],acquired['W'],acquired['tick']);req(r['sidecar_after']=='NO_GATE_NATIVE_STOCK_BANK','zero native stock bank no role address authority');zero_rows[name][key]=z
   elif tag=='relation-post':
    name=arm_name(r,'relation_train')
    req(current is not None and name==current['name']and len(current['training'].waves)==len(current['training'].summaries)==2 and pending is not None and pending['begin']['source']==key and key==rel_inv['held'][len(current['post'])],'actual stage3 full relation train then held source')
    z=free_panel(r,rel_inv['meta'][key],bpe,pending,rel_inv['directions'][key],TRANSPORT[name]);pending=None;req(r['sidecar_after']=='NO_GATE_NATIVE_STOCK_BANK','native stock address bank during stage3')
    if current['post']:same_owner_panel(z,next(iter(current['post'].values()))['owner_after'],next(iter(current['post'].values()))['W_after'],acquired['tick']+960)
    else:req(z['clock_before']==acquired['tick']+960,'actual stage3 trained clock')
    current['post'][key]=z
   elif tag=='direct-retention':
    name=arm_name(r,'relation_train');req(current is not None and name==current['name']and len(current['post'])==32 and pending is None and key==direct['held'][len(current['ret'])],'actual stage3 direct retention held order');z=free_panel(r,direct['meta'][key],bpe);post=next(iter(current['post'].values()));same_owner_panel(z,post['owner_after'],post['W_after'],acquired['tick']+960);current['ret'][key]=z
   else:raise RuntimeError('unexpected actual native panel '+tag)
   continue
  if st=='arm_terminal':
   if r['phase']=='zero_relation':
    name=r['arm'];rs=zero_rows[name];req(name==ARMS[len(zero_complete)]and len(rs)==32 and pending is None and r['owner']==acquired['owner']and r['W']==acquired['W']and r['tick']==acquired['tick']and r['summary']==simple_summary(rs)and r['qualified_prior']==sum(x['qualified_prior']for x in rs.values()),'actual zero transfer exact acquired owner restored and summary');zero_complete.append(name);zero_terminals[name]=dict(owner=r['owner'],W=r['W'],tick=r['tick'],qualified_prior=r['qualified_prior'])
   else:
    name=arm_name(r,'relation_train');req(current is not None and name==current['name']and len(current['post'])==32 and len(current['ret'])==16 and r['summary']==simple_summary(current['post'])and current['terminal']is None,'actual stage3 complete relation/retention panels');retknown,detail=direct_criteria(direct,baseline,current['ret']);retained=sorted(set(known)&set(retknown));req(r['retained_prior_refs']==retained and r['prior_ref_detail']==detail,'actual specific prior direct component retention receipt')
    post=next(iter(current['post'].values()));req(r['owner']==post['owner_after']and r['clock']==acquired['tick']+960,'actual stage3 terminal learned owner/clock');current['terminal']=dict(owner=r['owner'],W_post=post['W_after'],clock=r['clock'],retained_prior_refs=retained,all_qualified_after=sorted(retknown),newly_qualified_after=sorted(set(retknown)-set(known)),prior_ref_detail=detail)
   continue
  if st=='arm_restored':
   name=arm_name(r,'relation_train');req(current is not None and name==current['name']and current['terminal']is not None and r['owner']==acquired['owner']and r['W']==acquired['W']and r['tick']==acquired['tick'],'actual same acquired direct state restored after relational training');current['restored']=dict(owner=r['owner'],W=r['W'],tick=r['tick']);stage_arms[name]=current;stage_complete.append(name);current=None;continue
  if st=='terminal':
   req(acquired is not None and zero_complete==list(ARMS)and (not known or stage_complete==list(ARMS))and current is None and active is None and pending is None and r['status']=='COMPLETE'and r['owner']==acquired['owner']and r['qualified_old_refs']==sorted(known)and r['stage3_executed']==bool(known),'actual G6 terminal same acquired owner, conditional stage3');terminal=dict(status=r['status'],owner=r['owner'],qualified_old_refs=r['qualified_old_refs'],stage3_executed=r['stage3_executed'],wall=r['wall']);continue
  tr=direct_train if acquired is None else current['training']if current else None;req(tr is not None,'native training only direct/actual stage3 arm, never zero transfer')
  if st=='train_query':
   if acquired is None:tr.train_query(r)
   else:req(pending is not None and pending['begin']['source']==r['key'],'actual stage3 train source prepare join');tr.train_query(r,pending,rel_inv['directions'][r['key']],TRANSPORT[current['name']]);pending=None
  elif st=='writer':tr.writer(r)
  elif st=='ca3_write':tr.ca3_write(r)
  elif st=='training':tr.wave_done(r)
  elif st=='wave_source_summary':tr.wave_summary(r)
  elif st=='native_pair_credit':pass
  else:raise RuntimeError('unexpected stage '+st)
 req(start is not None and direct is not None and prefix is not None,'actual G6 raw prefix')
 incomplete=dict(direct_block_partial={str(k):len(v)for k,v in blocks.items()if k>len(gates)},direct_training_partial=direct_train.summary(),zero_partial={k:len(v)for k,v in zero_rows.items()if k not in zero_complete},relation_train_partial=None if current is None else dict(name=current['name'],training=current['training'].summary(),post=len(current['post']),retention=len(current['ret'])),pending_source=active is not None or pending is not None)
 return dict(start=start,direct=direct,direct_train=direct_train,baseline=baseline,blocks=blocks,gates=gates,known=known,acquired=acquired,zero_inv=zero_inv,zero_rows={k:zero_rows[k]for k in zero_complete},zero_complete=zero_complete,zero_terminals=zero_terminals,rel_inv=rel_inv,stage_arms=stage_arms,stage_complete=stage_complete,terminal=terminal,prefix=prefix,stage_counts=dict(counts),incomplete=incomplete)

def counts(rs):
 rs=list(rs);tg=[r for r in rs if r['response']is not None];qu=[r for r in rs if r['transport']['qualified']]
 return dict(n=len(rs),target_n=len(tg),exact=sum(r['exact']is True for r in tg),first_correct=sum(r['first_correct']for r in tg),first_eventful=sum(r['first_eventful']for r in rs),learned_eos_flag=sum(r['learned_eos']for r in rs),immediate_eos=sum(r['immediate_eos']for r in rs),eventless_decisions=sum(r['eventless_decisions']for r in rs),physical_ticks=sum(r['ticks']for r in rs),first_winners=dict(collections.Counter(str(r['scores'][0]['winner'])for r in rs)),transport_qualified=len(qu),transport_base_cleanup_matches=sum(r['transport']['base_matches_cleanup']for r in qu))
def direct_detail(rows,direct):
 g=collections.defaultdict(list)
 for r in rows.values():g[r['direct_template']].append(r)
 pairs=[]
 for ref in sorted(cv.BADGES):
  z=[r for r in rows.values()if r['ref']==ref];req(len(z)==2,'complete direct independent-template pair');a,b=sorted(z,key=lambda x:x['direct_template']);ra=a['scores'][0]['read'];rb=b['scores'][0]['read'];
  pairs.append(dict(ref=ref,first_template=dict(exact=a['exact'],first_correct=a['first_correct'],pole_count=len(a['poles']),indices=a['indices'],poles=[p['sha']for p in a['poles']],first_score=a['scores'][0]['score_sha'],ticks=a['ticks']),second_template=dict(exact=b['exact'],first_correct=b['first_correct'],pole_count=len(b['poles']),indices=b['indices'],poles=[p['sha']for p in b['poles']],first_score=b['scores'][0]['score_sha'],ticks=b['ticks']),raw_q_cos=cos(np.asarray(a['transport']['raw_query']),np.asarray(b['transport']['raw_query'])),selected_q_cos=cos(np.asarray(a['transport']['returned']),np.asarray(b['transport']['returned'])),actual_decoder_q_cos=cos(np.asarray(ra['decoder_q']),np.asarray(rb['decoder_q']))if ra and rb else None))
 return dict(total=counts(rows.values()),templates={str(k):counts(v)for k,v in g.items()},source_separation=direct_separation(rows,direct),same_ref_template_pairs=pairs)

def relation_detail(rows,inv):
 g=collections.defaultdict(list)
 for z in rows.values():
  g[z['category']].append(z);g['prior_qualified'if z['qualified_prior']else'prior_unqualified'].append(z)
  if z['qualified_prior']:g[z['category']+'/prior_qualified'].append(z)
  elif z['response']is not None:g[z['category']+'/new_supervisor_only'].append(z)
 by=inv['meta'];kinds={}
 for typ in ('role_reversal','query_contrast'):
  buckets=collections.defaultdict(list)
  for k,z in rows.items():
   m=by[k];key=(m['category'],m['context'],m['template'],tuple(sorted(m['participants'])),m['query'])if typ=='role_reversal'else (m['category'],m['context'],m['template'],m['participants']);buckets[key].append(k)
  ps=[]
  for ks in buckets.values():
   req(len(ks)==2,'actual full held relation source pairs');k,l=ks;x,y=rows[k],rows[l];xr,yr=by[k],by[l]
   if typ=='role_reversal':req(tuple(reversed(xr['participants']))==tuple(yr['participants'])and xr['query']==yr['query'],'genuine opposite participant pair')
   else:req(xr['participants']==yr['participants']and xr['query']!=yr['query'],'genuine query contrast')
   target_both=x['response']is not None and y['response']is not None;target_diff=target_both and x['response']!=y['response'];ps.append(dict(keys=ks,category=x['category'],both_prior=bool(x['qualified_prior']and y['qualified_prior']),both_target=target_both,target_differs=target_diff,both_exact=x['exact']is True and y['exact']is True,both_first_correct=x['first_correct']and y['first_correct'],both_eventful=x['first_eventful']and y['first_eventful'],distinct_eventful_outputs=x['scores'][0]['winner']is not None and y['scores'][0]['winner']is not None and x['scores'][0]['winner']!=y['scores'][0]['winner'],geometry={f+'_cos':cos(np.asarray(x['transport'][f]),np.asarray(y['transport'][f]))if x['transport'].get(f)is not None and y['transport'].get(f)is not None else None for f in ('raw_query','cleanup_raw','base','returned','physical_first')}))
  kinds[typ]=dict(n=len(ps),both_prior=sum(x['both_prior']for x in ps),both_prior_distinct_target=sum(x['both_prior']and x['target_differs']for x in ps),both_prior_exact_distinct=sum(x['both_prior']and x['target_differs']and x['both_exact']for x in ps),all_distinct_target=sum(x['target_differs']for x in ps),all_distinct_target_both_exact=sum(x['target_differs']and x['both_exact']for x in ps),pairs=ps)
 return dict(total=counts(rows.values()),groups={k:counts(v)for k,v in g.items()},role_query=kinds)
def compare_relation(base,other):
 req(set(base)==set(other),'matched same held source inventory')
 out=[]
 for k,a in base.items():
  b=other[k];x=a['transport'];y=b['transport'];out.append(dict(key=k,category=a['category'],prior_qualified=a['qualified_prior'],same_base=x['base_sha']==y['base_sha'],same_returned=x['returned_sha']==y['returned_sha'],same_score=a['scores'][0]['score_sha']==b['scores'][0]['score_sha'],same_read=(a['scores'][0]['read']or{}).get('sha')==(b['scores'][0]['read']or{}).get('sha'),base_exact=a['exact'],candidate_exact=b['exact'],base_eventful=a['first_eventful'],candidate_eventful=b['first_eventful'],tick_delta=b['ticks']-a['ticks'],returned_cos=cos(np.asarray(x['returned']),np.asarray(y['returned']))))
 return dict(n=len(out),same_base=sum(x['same_base']for x in out),same_returned=sum(x['same_returned']for x in out),same_score=sum(x['same_score']for x in out),same_read=sum(x['same_read']for x in out),lost_eventful=sum(x['base_eventful']and not x['candidate_eventful']for x in out),gained_eventful=sum(not x['base_eventful']and x['candidate_eventful']for x in out),tick_delta=sum(x['tick_delta']for x in out),rows=out)

def summarize(d):
 result=dict(scope='independent actual G6 named hidden component direct gate, zero relation transfer, conditional supervised stage3. No new native owner/ticks/GPU. Actual visible BPE identity names distinct not opaque ref proof; hidden labels supervisor-only until acquired held evidence.',prefix=d['prefix'],stage_counts=d['stage_counts'],terminal=d['terminal'],incomplete=d['incomplete'],initial_owner=d['start']['owner'],initial_W=d['start']['W'],direct_inventory=dict(n=32,train=16,held=16,refs=sorted(cv.BADGES),teacher_only=True,prompt_name_ref_exact=True,all_hidden_target_BPE_absent=True),
             direct_pristine=direct_detail(d['baseline'],d['direct'])if len(d['baseline'])==16 else dict(incomplete_count=len(d['baseline'])),direct_training=d['direct_train'].summary(),direct_completed_gates=d['gates'],direct_completed_blocks={str(g['block']):direct_detail(d['blocks'][g['block']],d['direct'])for g in d['gates']},qualified_prior_map=d['known'],acquired=d['acquired'],zero_relation_coverage=d['zero_inv']['coverage']if d['zero_inv']else None,zero_completed=d['zero_complete'],zero_terminals=d['zero_terminals'],zero_relation={},zero_paired_stock={},stage3_coverage=d['rel_inv']['coverage']if d['rel_inv'] else None,stage3_completed=d['stage_complete'],stage3={},stage3_paired_stock={},rows={})
 result['rows']['direct_pristine']=list(d['baseline'].values())if len(d['baseline'])==16 else []
 result['rows']['direct_completed_blocks']={str(g['block']):list(d['blocks'][g['block']].values())for g in d['gates']}
 result['rows']['direct_training']=d['direct_train'].records()
 for name,rows in d['zero_rows'].items():
  result['zero_relation'][name]=relation_detail(rows,d['zero_inv'])
  result['rows']['zero_'+name]=list(rows.values())
  if name!='stock':result['zero_paired_stock'][name]=compare_relation(d['zero_rows']['stock'],rows)
 for name,a0 in d['stage_arms'].items():
  result['stage3'][name]=dict(training=a0['training'].summary(),relation=relation_detail(a0['post'],d['rel_inv']),retention=direct_detail(a0['ret'],d['direct']),terminal=a0['terminal'],restored=a0['restored'])
  result['rows']['stage3_'+name]=dict(training=a0['training'].records(),relation=list(a0['post'].values()),direct_retention=list(a0['ret'].values()))
  if name!='stock':result['stage3_paired_stock'][name]=compare_relation(d['stage_arms']['stock']['post'],a0['post'])
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prefix-bytes',type=int);a=p.parse_args();d=load(a.input,BPE(a.vocab),a.prefix_bytes);r=summarize(d);raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
 if a.out.suffix=='.gz':
  with open(a.out,'wb')as f:
   with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
 else:a.out.write_bytes(raw)
 s={k:v for k,v in r.items()if k!='rows'};a.out.with_name('summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n');print('prefix',r['prefix'],'direct gates',[(g['block'],g['qualified_refs'])for g in r['direct_completed_gates']],'zero complete',r['zero_completed'],'stage3',r['stage3_completed']);
 for k,v in r['direct_completed_blocks'].items():print('block',k,v['total'])
 for k,v in r['zero_relation'].items():print('zero',k,v['total'])
if __name__=='__main__':main()
