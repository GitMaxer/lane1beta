"""Actual native conditional-context learning, same BPE prompt different ACh context."""
import argparse,dataclasses,functools,json,random
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2293,2297),required=True);p.add_argument('--arm',choices=('raw','surface','family'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
import os,re,collections
families,colors={2293:((('carry','carrying','carried','carries'),('create','creating','created','creates')),('red','blue')),2297:((('study','studying','studied','studies'),('close','closing','closed','closes')),('tan','pink'))}[a.seed]
templates=('The label reads {}. Report the code.','I see {}. What is its code?')
cases=[]
for condition,forms,view in [('train',(0,1),0),('heldout-wording',(0,1),1),('heldout-form',(2,3),0),('heldout-both',(2,3),1)]:
 split='train'if condition=='train'else 'heldout'
 for i in forms:
  for j,family in enumerate(families):
   w=family[i];answer=colors[j];target=c.encode_text(answer);assert len(target)==1
   pair=f'{condition}-{i}';key=f'{pair}-{j}'
   cases.append(Case(key,'A',split,condition,templates[view].format(w),target[0],answer,pair,j,view))
assert len(cases)==16 and sum(z.split=='train'for z in cases)==4
# Independent source-only edit patterns: base -> forms. No target, no heldout family words in fit.
calibration=(('try','trying','tried','tries'),('save','saving','saved','saves'),('pack','packing','packed','packs'))
rules=set();suffixes=set()
for group in calibration:
 base=group[0];common=os.path.commonprefix(group)
 suffixes.update(w[len(common):]for w in group)
 for slot,word in enumerate(group):
  shared=os.path.commonprefix((base,word));rules.add((slot,base[-1],base[len(shared):],word[len(shared):]))
rules=sorted(rules);suffixes=sorted(suffixes)
training_sources=[tuple(g[:2])for g in families];stems=[os.path.commonprefix(g)for g in training_sources];bases=[g[0]for g in training_sources]
assert len(set(stems))==len(set(bases))==2
# Rule-derived finite dictionary, exact reversible surface provenance. Ambiguous forms abstain.
generated=collections.defaultdict(list)
for i,base in enumerate(bases):
 # Calibration lesson ordinal gives source transformation class, not answer labels.
 # Match observed terminal character first; otherwise only unanimously supported map.
 for slot in range(len(calibration[0])):
  candidates=[r for r in rules if r[0]==slot and (not r[2]or base.endswith(r[2]))]
  matched=[r for r in candidates if r[1]==base[-1]]
  edits={(r[2],r[3])for r in (matched or candidates)}
  if len(edits)!=1:continue
  old,new=next(iter(edits));word=(base[:-len(old)]if old else base)+new
  generated[word].append({'family':i,'base':base,'source_slot':slot,'ending_support':bool(matched),'remove':old,'append':new})
 for word in training_sources[i]:generated[word].append({'family':i,'base':base,'source':'observed train'})
def transducer(w):
 matches={x['family']for x in generated.get(w,[])};return next(iter(matches))if len(matches)==1 else None
def prefix(w):
 matches=[i for i,s in enumerate(stems)if w.startswith(s)and w[len(s):]in suffixes];return matches[0]if len(matches)==1 else None
assert all(transducer(w)==i for i,g in enumerate(training_sources)for w in g)
def word_vec(w):return normalize(torch.stack([normalize(c.get_vec64(t),dim=0)for t in c.encode_text(w)]).mean(0),dim=0)
prototypes=[normalize(torch.stack([word_vec(w)for w in group]).mean(0),dim=0)for group in training_sources]
# Nonfamily near strings, specified before fit, to audit false type admission.
near={2293:('carrier','carriage','creative','creation','carryover'),2297:('student','studious','closure','closet','studyroom')}[a.seed]
source_fit={'calibration':calibration,'rules':rules,'suffixes':suffixes,'training_sources':training_sources,'stems':stems,'bases':bases,'prototypes':[sha(v)for v in prototypes],'dictionary':dict(generated),'negative_preflight':[{'word':w,'prefix':prefix(w),'transducer':transducer(w),'bpe':c.encode_text(w)}for w in near]}
# Source-only dictionary identifies an actual reversible full BPE span.
# A caller-qualified CA3 sparse address may replace ONE anchor bit, not
# append fake BPE IDs or change the full dense raw VSA input.
import hashlib
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
mods=[];preps=[];imprints=[];all_imprints=[];address_log=[];address_mode=a.arm;active_source=None;address_scope=None;imprint_call=0;native_prepare=c._prepare_language_query
def source_receipt(seq):
 words=re.findall(r'[A-Za-z]+',c.decode_tokens(seq).lower());matches=[(w,i)for w in words if (i:=transducer(w))is not None]
 if len(matches)!=1:return None
 w,i=matches[0];span=c.encode_text(w);starts=[j for j in range(len(seq)-len(span)+1)if seq[j:j+len(span)]==span]
 if len(starts)!=1:return None
 return {'word':w,'family':i,'base':bases[i],'span':span,'start':starts[0],'raw_ids':list(seq),'provenance':generated[w]}
def mix_key(k,j):return int.from_bytes(hashlib.blake2b(str(k).encode('ascii')+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
def address(token_ids,normalize=True):
 global imprint_call
 seq=list(map(int,token_ids));unique={}
 for j,t in enumerate(seq):
  if t not in unique:unique[t]=(seq[j-1]if j else -1,seq[j+1]if j+1<len(seq)else -2)
 applicable=active_source if address_scope=='retrieve' or (address_scope=='imprint' and imprint_call==0)else None
 if address_scope=='imprint':imprint_call+=1
 # Use only an actually surviving raw-source span token that occurs once.
 anchor=None
 if applicable is not None:
  valid=[t for t in applicable['span']if seq.count(t)==1 and applicable['raw_ids'].count(t)==1]
  anchor=valid[0]if valid else None
 out=torch.zeros(2048,dtype=torch.float32);used=set();replaced=None;replacement_bit=None
 if anchor is not None and address_mode!='raw':
  replaced=('source_family',applicable['base'])if address_mode=='family'else ('source_surface',applicable['word'])
  replacement_bit=mix_key(replaced,2);used.add(replacement_bit)
 for t in sorted(unique):
  prev,nxt=unique[t];keys=(t,(t,prev),(t,nxt))
  if t==anchor and address_mode!='raw':
   # Stable canonical family namespace or surface-specific changed-hash sham.
   keys=(t,(t,prev)) # replacement already reserved, exact stable address bit
  for j,key in enumerate(keys):
   b=mix_key(key,j)
   while b in used:b=(b+1)%2048
   used.add(b)
 out[list(used)]=1.
 if address_scope is not None:address_log.append({'scope':address_scope,'raw_ids':seq,'n':len(used),'anchor':anchor,'source':applicable,'replacement':replaced,'replacement_bit':replacement_bit,'sha':sha(out)})
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0)if normalize else out
ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 global active_source,address_scope
 seq=c.encode_text(prompt);receipt=source_receipt(seq);prior=(active_source,address_scope);active_source,address_scope=receipt,'retrieve';start=len(address_log)
 kw['query_preparation_mode']='consistent'
 try:out=native_prepare(prompt,q,*args,**kw)
 finally:active_source,address_scope=prior
 preps.append({'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock':int(c.chemistry.tick),'raw_ids':seq,'content_ids':c.clause_content_ids(seq)or seq,'source':receipt,'addresses':address_log[start:]})
 return out
c._prepare_language_query=prepare
original_imprint=ReadoutBanks._imprint_ca3_pole
@functools.wraps(original_imprint)
def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):
 global active_source,address_scope,imprint_call
 # Actual training stimulus content can be mapped to full observed prompt(s)
 # only when source provenance identical; ambiguous if not, abstain.
 matched=[z['source']for z in preps if z['content_ids']==list(stimulus_ids)]
 rec=matched[0]if matched and all(v==matched[0]for v in matched)else None
 prior=(active_source,address_scope,imprint_call);active_source,address_scope,imprint_call=rec,'imprint',0;start=len(address_log);n0=int(readout.w_ca3_attractors.shape[0])
 try:idx=original_imprint(readout,query,stimulus_ids,response_content_ids,f_mod);assert imprint_call==2
 finally:active_source,address_scope,imprint_call=prior
 ar=address_log[start:];assert len(ar)==2 and ar[0]['raw_ids']==list(stimulus_ids) and ar[1]['raw_ids']==list(response_content_ids)and ar[1]['source']is None and ar[1]['replacement']is None
 imprints.append({'stimulus':ar[0],'response':ar[1],'row':idx,'rows_before':n0,'rows_after':int(readout.w_ca3_attractors.shape[0]),'dense_query':sha(query),'sdr_row_sha':sha(readout.w_ca3_sdr[idx])})
 return idx
ReadoutBanks._imprint_ca3_pole=staticmethod(imprint)
original_generate=c.pure_neural_generate_response
@functools.wraps(original_generate)
def generate(*args,**kw):kw['query_preparation_mode']='consistent';return original_generate(*args,**kw)
c.pure_neural_generate_response=generate

def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'ach':float(c.chemistry.s.ach)}
def evaluate(label):
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;preps.clear();mods.clear();address_log.clear();row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3);assert owner()==pin
   emit({'stage':'free','label':label,'case':case.key,'row':row,'mods':list(mods),'preps':list(preps)})
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True,'owner':pin})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'source_fit':source_fit})
 assert a.arm=='raw'
 import gzip
 histroot=Path(__file__).parent.parent/'architecture-adaptive-edit-sparse-address'
 h0=list(map(json.loads,gzip.open(histroot/f'{a.seed}-raw-results'/f'{a.seed}-raw-main.jsonl.gz','rt')))
 assert owner()==h0[0]['owner'];emit({'stage':'initial_gate','exact':True})
 initial_bank=c.dendritic_plateau_readout.w_ca3_sdr.detach().clone();initial_usage=c.dendritic_plateau_readout.sdr_column_usage.detach().clone()
 train=[z for z in cases if z.split=='train']
 for wave in range(1,4):
  schedule=[]
  for rep in range(3):
   for j in range(2):
    pair=train[2*j:2*j+2];reverse=((wave-1)*3+rep+j)%2==1;schedule.extend(pair[::-1]if reverse else pair)
  pairs=[TokenizedDialogPair('ask_to_test_edit_transducer',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();address_log.clear();imprints.clear();credit=[];original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps),'imprints':list(imprints),'pole_rows':int(c.dendritic_plateau_readout.w_ca3_attractors.shape[0])})
  check_vocab(c,ids);all_imprints.extend(imprints)
 evaluate('after_training')
 def replay(mode):
  bank=initial_bank.clone();usage=initial_usage.clone()
  def bits(rec,source):
   seq=rec['raw_ids'];unique={}
   for j,t in enumerate(seq):
    if t not in unique:unique[t]=(seq[j-1]if j else -1,seq[j+1]if j+1<len(seq)else -2)
   anchor=rec['anchor'] if source else None;used=set()
   if anchor is not None and mode=='family':
    src=rec['source'];assert src is not None and anchor in seq and anchor in src['span'];used.add(mix_key(('source_family',src['base']),2))
   for t in sorted(unique):
    prev,nxt=unique[t];keys=(t,(t,prev))if anchor==t and mode=='family' else (t,(t,prev),(t,nxt))
    for j,key in enumerate(keys):
     b=mix_key(key,j)
     while b in used:b=(b+1)%2048
     used.add(b)
   out0=torch.zeros(2048,dtype=bank.dtype,device=bank.device);out0[list(used)]=1.
   if mode=='raw' or not source:assert sha(out0)==rec['sha']
   return out0
  for x in all_imprints:
   stim=bits(x['stimulus'],True);response=bits(x['response'],False);bi=torch.clamp(stim+.95*response,max=1.2);usage.add_((bi>0).float()*.25)
   assert len(bank)==x['rows_before'] and len(bank)<4096
   if x['rows_after']==len(bank)+1:
    assert x['row']==len(bank);bank=torch.cat([bank,bi.unsqueeze(0)],dim=0)
   else:
    assert x['rows_after']==len(bank)and 0<=x['row']<len(bank);bank[x['row']]=torch.max(bank[x['row']],bi)
   if mode=='raw':assert sha(bank[x['row']])==x['sdr_row_sha']
  return bank,usage
 r=c.dendritic_plateau_readout;assert len(all_imprints)==36
 raw_bank,raw_usage=replay('raw');family_bank,family_usage=replay('family');assert torch.equal(raw_bank,r.w_ca3_sdr)and torch.equal(raw_usage,r.sdr_column_usage)
 def durable():return {'W':sha(l.w_projector),'dense':sha(r.w_ca3_attractors),'salience':sha(r.w_ca3_salience),'trace':sha((r.w_episode_trace,r.w_episode_trace_len)),'clock':int(c.chemistry.tick)}
 pin=owner();ds=durable();snapshot=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
 with torch.no_grad():r.w_ca3_sdr.copy_(family_bank);r.sdr_column_usage.copy_(family_usage)
 address_mode='family';installed=owner();assert durable()==ds
 emit({'stage':'migration','before':pin,'after':installed,'durable':ds,'provenance_imprints':len(all_imprints),'raw_bank_exact':True,'raw_usage_exact':True,'family_bank_sha':sha(family_bank),'family_usage_sha':sha(family_usage)})
 try:evaluate('migrated_family');assert owner()==installed and durable()==ds
 finally:
  address_mode='raw';c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop;r=c.dendritic_plateau_readout
  random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
 assert owner()==pin and durable()==ds;emit({'stage':'migration_restore','exact':True,'owner':pin});evaluate('raw_return')
 emit({'stage':'summary','status':'complete','owner':owner(),'pole_rows':int(c.dendritic_plateau_readout.w_ca3_attractors.shape[0])})
finally:c.close()
