#!/usr/bin/env python3
"""Independent exact-source/BPE/read/writer evidence for actual V23 parity.
Streams a stable complete prefix; no native owner and no output semantics claim.
"""
from __future__ import annotations
import argparse,base64,collections,hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'P11'))
from audit_v14_stock import tensor,tensor_native_sha,canon,sha,req,ASCII_BPE,native_sha
EOS=50256;MODES=('source_cue','factorized_adaptive')
PATTERNS=(re.compile(rb'(?P<context>Dawn) file: (?P<sender>[A-Z][a-z]{1,15}) (?P<sender_mark>sent) a parcel (?P<recipient_mark>to) (?P<recipient>[A-Z][a-z]{1,15})\. Give the (?P<asked>sender|recipient) badge\.'),re.compile(rb'(?P<context>Night) file: (?P<recipient>[A-Z][a-z]{1,15}) (?P<recipient_mark>received) a parcel (?P<sender_mark>from) (?P<sender>[A-Z][a-z]{1,15})\. Identify the (?P<asked>sender|recipient) badge\.'))
def parse(raw):
 for i,p in enumerate(PATTERNS):
  m=p.fullmatch(raw)
  if m:return i,m
 raise RuntimeError('exact observed literal source grammar')
def source_inventory(start,bpe):
 cases={x['key']:x for x in start['cases']};witness={x['source']:x for x in start['source_witnesses']};req(len(cases)==len(witness)==34 and set(cases)==set(witness),'actual full fixed source roster');teachers={x['response_ids'][0]for x in cases.values()if x['response']is not None};req(len(teachers)==4,'four independently declared hidden one-token teachers');keys={}
 for k,x in cases.items():
  raw=x['prompt'].encode();i,m=parse(raw);role=m.group('asked').decode();key=['observed_badge_role',role,m.group(role).decode()];w=witness[k];v=w['source_witness'];ids=bpe.encode(raw);req(ids==x['prompt_ids']==w['prompt_ids']and not set(ids)&teachers and i==x['variant']==v['template'] and key==v['key'] and v['raw_sha']==sha(raw),'independent actual BPE source identity; no hidden label in prompt');req(v['role']==role and v['literal']==key[2]and v['authority']=='literal_supplied_grammar_only_no_teacher','literal requested role/ref source only');p=0;offsets=[]
  for j,t in enumerate(ids):
   z=bpe.piece(t);offsets.append((p,p+len(z),j,t));p+=len(z)
  def want(span):
   a,b=span;hit=[(j,t)for l,r,j,t in offsets if l<b+1 and r>a+1];return dict(span=list(span),literal=raw[a:b].decode(),sites=[j for j,t in hit],ids=[t for j,t in hit])
  root=want(m.span(role));req(all(v[k]==z for k,z in root.items()) and v['query']==want(m.span('asked'))and v['context']==want(m.span('context')),'actual literal source span receipt');req(v['participants']==[dict(role=r,reference=want(m.span(r)),role_marker=want(m.span(r+'_mark')))for r in ('sender','recipient')],'actual both participant observed BPE spans');keys[k]=key
  if x['response']is not None:req(bpe.encode(x['response'].encode())==x['response_ids'] and len(x['response_ids'])==1,'actual hidden answer only teacher singleton');
  else:req(x['response_ids']==[],'actual no negative teacher')
 return cases,witness,keys

def state_group():return dict(panels=[],nested=[],records=collections.Counter(),writer=[],relation=[],ca3=[],trace=[],training=[],hmce=[],path=[],read_join=0,score_n=0,eventful=0,negative=0,phys=0,transports=0,angle_max_error=0.,norm_max_error=0.,terminal=None,restored=False,current_source=None,current_receipts=[],stamps=collections.defaultdict(list),chart_obs=[],chart_read_immutable=0)
def check_panel(r,g,case,start):
 expected=list(case['response_ids'])+[EOS]if case['response']is not None else[];req(r['expected']==expected,'actual expected held/teacher singleton or no negative target');ranks=r['ranks'];recs=r['receipts'];act=r['actual'];events=r['events'];phys=[x for x in events if x['stage']=='physical'];req(len(ranks)==len(recs)==len(act['raw_decisions'])==act['decision_count'] and len(phys)==act['physical_ticks'],'actual native free score/physical receipt cardinality');g['phys']+=len(phys);g['score_n']+=len(ranks)
 for row,rec,d in zip(ranks,recs,act['raw_decisions']):
  b=base64.b64decode(row['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(a.shape==(50257,)and np.isfinite(a).all()and sha(b)==row['score_f32_sha256'] and rec['vocabulary']==row['full_vocabulary_count']==50257 and rec['vocabulary_sha256']==VOCAB_SHA,'actual ordered full-vocabulary FP32 bytes');pos=row['position'];req(pos==rec['position']==d['position'] and row['prefix']==rec['prefix'] and type(row['eventful'])is bool and row['eventful']==rec['eventful']==d['eventful']and int(a.argmax())==rec['argmax']==d['argmax'],'actual native position/prefix/event/argmax join');target=expected[pos]if pos<len(expected)and row['prefix']==expected[:pos]else None;req(row['target']==target,'actual target observed only by external evaluator');frames=[x for x in phys if not x['prep']and x['position']==pos];req([x['tick']for x in frames]==rec['physical_frame_ticks'],'actual physical decoder tick join')
  if row['eventful']:
   req(row['winner']==rec['argmax'] and d['selected']==rec['argmax'],'actual eventful committed native argmax');hits=[x for x in events if x['stage']=='decoder_component'and x['pos']==pos and x['prefix']==row['prefix'] and tensor_native_sha(tensor(x['read']),x['read']['shape'],x['read']['dtype'])==row['feature_sha256']];req(hits,'actual committed read raw cap bytes, not inferred q');g['read_join']+=1;g['eventful']+=1
  else:req(d['selected']is None,'eventless no committed token')
 req(act['decision_ids']==[d['selected']for d in act['raw_decisions']if d['selected']is not None],'actual raw selected decision IDs');
 if case['response']is None:
  g['negative']+=1;req(r['exact']is None and g['current_source']==r['source'],'unknown read only no answer authority');rel=[x for x in g['current_receipts']if x['stage']=='relation_read'];ap=[x for x in g['current_receipts']if x['stage']=='actual_apical_context'];req(rel and all(x['eligible']==0 and x['selected']==-1 and x.get('empty_source_bank') is True and not x['fallback']for x in rel)and ap and all(x['row']is None for x in ap),'actual unknown no foreign native bank or apical row')
 st=r['owner_after'];g['stamps'][r['tag']].append(st);req(st['clock']==(0 if r['tag']=='pre'else 80),'actual pre/post owner clock');
 if r['tag']=='pre':req(st['owner']==start['owner']and st['W']==start['W']and st['rng']==start['rng'],'actual exact pre native owner/W/RNG');
 req(all(x==st for x in g['stamps'][r['tag']]),'exact same pre/post owner/W/RNG/row/chart per panel')
 g['panels'].append((r['tag'],r['source'],sha(canon({k:v for k,v in r.items()if k not in ('mode','implementation')}))))

def check_nested(z,g,cases,witness,keys):
 st=z['stage'];g['records'][st]+=1;g['nested'].append((st,sha(canon(z))))
 if st=='hmce_begin':
  k=z['source'];x=cases[k];req(type(z['train'])is bool and z['split']==x['split'] and z['raw_sha']==sha(x['prompt'].encode())and z['prompt_ids']==x['prompt_ids']and z['source_witness']==witness[k]['source_witness']and (not z['train']or x['split']=='train'),'actual exact native source occurrence provenance');g['hmce'].append((z['train'],k));g['current_source']=k;g['current_receipts']=[]
 g['current_receipts'].append(z)
 if st=='source_transport':
  x=np.frombuffer(tensor(z['input']),dtype='<f4').astype(np.float64);y=np.frombuffer(tensor(z['delivered']),dtype='<f4').astype(np.float64);req(x.shape==y.shape==(64,),'actual native q64 transport');
  if z['status']=='transported':
   n=np.linalg.norm(x);m=np.linalg.norm(y);req(n>0 and m>0,'actual nonzero native q');e=abs(m/n-1);a=abs(math.acos(max(-1,min(1,float(x@y/(n*m)))))-.35);req(e<2e-6 and a<2e-6,'actual q norm/angle receipt');g['transports']+=1;g['angle_max_error']=max(g['angle_max_error'],a);g['norm_max_error']=max(g['norm_max_error'],e)
  else:req(np.array_equal(x,y),'actual refusal/unknown/zero unchanged q')
  if 'chart_observation'in z:
   req(type(z['chart_observation'])is bool and type(z['training_scope'])is bool,'actual chart Boolean source scope');
   if z['chart_observation']:
    req(z['training_scope'] and z['observation'] is not None and cases[z['source']]['split']=='train','actual chart update TRAIN only');g['chart_obs'].append((z['preparation_ordinal'],z['source'],z['observation']['observation_index']))
   else:
    req(z['state_before']==z['state_after'] and z['observation']is None,'actual chart state immutable on read/repeated cleanup');g['chart_read_immutable']+=int(not z['training_scope'])
 if st in ('writer','relation_write','ca3_write','relation_trace','training'):
  field={'writer':'writer','relation_write':'relation','ca3_write':'ca3','relation_trace':'trace','training':'training'}[st];g[field].append(z)

def complete_train(g,cases,train):
 if not g['training']:return None
 req(len(g['training'])==1,'one actual training wave');t=g['training'][0];req(t['lessons']==train and t['expected_positions']==16 and t['physical_ticks']==80 and t['end_tick']-t['start_tick']==80 and len(g['writer'])==16 and len(g['relation'])==len(g['ca3'])==len(g['trace'])==8,'actual fixed teacher/writer/trace schedule');writers=[x['receipt']for x in g['writer']];req(sum(x['scored']for x in writers)==t['scored']and t['scored']+t['eventless']==16,'actual native scored/eventless writer tally');req([x['target']for x in writers]==[v for k in train for v in (cases[k]['response_ids'][0],EOS)]and [x['position']for x in writers]==[0,1]*8,'actual teacher target content+EOS writer order');
 if g['chart_obs']:req(g['chart_obs']==[(i+1,k,i+1)for i,k in enumerate(train)],'exact one first actual chart observation per train preparation')
 for k,z,c,tr in zip(train,g['relation'],g['ca3'],g['trace']):
  req(z['source']==c['key']==tr['source']==k and z['row']==c['selected']==tr['row'] and z['query_sha']==c['q']['sha256'] and z['actual_stimulus_ids']==c['stimulus_ids'] and z['raw_sha']==sha(cases[k]['prompt'].encode()) and set(c['stimulus_ids'])<=set(cases[k]['prompt_ids']) and c['response_content_ids']==cases[k]['response_ids'] and c['n_after']-c['n_before']==int(z['new']),'actual source/teacher/CA3 writer/trace join')
 return dict(actual_lessons=8,actual_train_ticks=80,writer_positions=16,actual_scored=t['scored'],actual_eventless=t['eventless'],actual_W_path=sum(float(x['w_applied'])for x in writers),mesh_vector_path=sum(float(x['actual_applied_norm'])for x in writers),mesh_path=sum(float(x['mesh_applied'])for x in writers),temporal_path=sum(float(x['temporal_applied'])for x in writers),actual_CA3_writes=8)

def run(raw,vocab):
 bpe=ASCII_BPE(vocab);groups=collections.defaultdict(state_group);start=terminal=None;h=hashlib.sha256();size=raw.stat().st_size;used=0;n=0;pairing={}
 with raw.open('rb')as f:
  while used<size:
   l=f.readline(size-used)
   if not l.endswith(b'\n'):break
   used+=len(l);h.update(l);n+=1;r=json.loads(l);st=r['stage']
   if st=='start':start=r;cases,witness,keys=source_inventory(start,bpe);continue
   if st=='terminal':terminal=r;continue
   if st=='same_mode_parity':pairing[r['mode']]=r;continue
   g=groups[r['mode'],r['implementation']]
   if st=='parity_panel':check_panel(r,g,cases[r['source']],start)
   elif st=='nested':check_nested(r['receipt'],g,cases,witness,keys)
   elif st=='arm_terminal':
    g['terminal']=r;req(g['stamps']['post'] and all(x==r['terminal']for x in g['stamps']['post']),'actual exact acquired owner/row/chart/W/RNG terminal')
   elif st=='restored':req(r['owner']==start['owner']and r['W']==start['W']and r['rng']==start['rng']and r['clock']==0,'actual same pristine owner/RNG restoration');g['restored']=True
 require_start=start is not None;req(require_start,'actual V23 raw start');counts={};compare={}
 for (m,i),g in groups.items():
  train=complete_train(g,cases,start['schedule']);counts[m+'/'+i]=dict(panels=len(g['panels']),native_scores=g['score_n'],actual_available_scores=g['eventful'],committed_read_joins=g['read_join'],physical_free_ticks=g['phys'],negative_panels=g['negative'],actual_transports=g['transports'],angle_max_error=g['angle_max_error'],norm_max_error=g['norm_max_error'],chart_observations=len(g['chart_obs']),chart_read_immutable_calls=g['chart_read_immutable'],actual_train=train,restored=g['restored'],source_occurrences=len(g['hmce']))
 for m in MODES:
  if (m,'old')not in groups or (m,'kernel_v23')not in groups:continue
  a,b=groups[m,'old'],groups[m,'kernel_v23'];p=min(len(a['panels']),len(b['panels']));q=min(len(a['nested']),len(b['nested']));diff=[(i,x[0],y[0])for i,(x,y)in enumerate(zip(a['nested'],b['nested']))if x!=y];p_diff=[(i,x[:2],y[:2])for i,(x,y)in enumerate(zip(a['panels'],b['panels']))if x!=y];compare[m]=dict(aligned_panels=p,exact_panels=p-len(p_diff),aligned_nested=q,exact_nested=q-len(diff),first_panel_difference=p_diff[:1],first_nested_difference=diff[:1])
 return dict(raw_complete_prefix_sha=h.hexdigest(),complete_bytes=used,initial_bytes=size,partial_bytes=size-used,records=n,source_roster_verified=34,terminal=terminal,groups=counts,paired_prefix=compare,scope='actual source/BPE/teacher/read/score/clock evidence and exact prefix parity, no independent efficacy')
VOCAB_SHA=native_sha(list(range(50257)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--vocab',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw,a.vocab);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(d,sort_keys=True))
