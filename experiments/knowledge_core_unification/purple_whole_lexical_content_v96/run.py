"""P96 exact P89 content-filter audit and isolated native CA3 writer replay."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,importlib.util,json,itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app import tokenizer as nt
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from sidecar import Codec,Sidecar,sha,require
import sidecar
from selector import select,LOGICAL
import ziwago.organism.flat as fm,ziwago.cognition.language.parts.banks as bm,ziwago.cognition.language.parts.readout_math as rm

PINS={'train.jsonl.gz':'891fec4cab6b1881a1552a62fc73fd8977f91d083ae6c41c1700562de8333f1a','teacher_A.json':'6ce4625f98393111e14d38a5ab22facdb0bb85c305823cd3d7abe60bd433b6ef',
      'train.json':'322e6d27ff8aa26f8ede6716e341fe0601342d3f5b05b3358235c8eceaeb983c','postA.native.jsonl.gz':'29b6869c287dd13e626d4390ce0457c77f7cadfec7b80c24f554cf17e0ba6d61',
      'postA.free.json':'6ab50527078d7c1cd73d003b3ee951ff169db2688ed59acfe7876e23ed725e5a','initial.pt':'3497e15e40b699cc4fa428353766ef90aad941ad4ca3044dc7ea5e8276455dd6','postA.pt':'afd7823d3cb9473ab09f3819a659b7c43c0453b8164feff82b3b19bbe92242fc',
      'p87_teacher':'7ebd76e3c4125b2b1df948191add95be61548fb315b60902a997090bb7b8cdbd','p87_free':'57738b6da7244a50b56e54e2dd5294fa6ce3e29f8487e74c88390eb831552bfe',
      'native_flat':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30','native_banks':'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294','native_math':'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f','p73':'c577045d24c2c69dd841897fbbdb89be112f56c9e1061bce85b8e0af279a18b6'}
FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage');MODES=('stock','whole','all')
EOS=50256


def fsha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()


def ledger(path,meta):
 rows=[];h=hashlib.sha256();size=0
 with gzip.open(path,'rb')as f:
  for l in f:h.update(l);size+=len(l);rows.append(json.loads(l))
 require((len(rows),size,h.hexdigest())==(meta['lines'],meta['raw_bytes'],meta['raw_sha']),'actual complete native ledger')
 return rows


def decode_tensor(r):
 b=base64.b64decode(r['b64'],validate=True);require(r['dtype']=='float32' and sha(b)==r['sha256'],'exact captured actual native tensor')
 x=np.frombuffer(b,dtype='<f4').copy().reshape(r['shape']);require(np.all(np.isfinite(x)),'finite native tensor');return torch.from_numpy(x)


def tsha(x):return sha(x.detach().cpu().contiguous().numpy().tobytes())


class Bank:
 def __init__(self,state):
  for k in FIELDS:setattr(self,k,state[k].detach().clone())
 def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)

class StockProxy:
 CONTENT_STOP=Flat.CONTENT_STOP
 def __init__(self,codec):self._id_to_token_raw=codec.raw_tokens;self._decoded_token_cache={}
 def decode_tokens(self,ids):return Flat.decode_tokens(self,ids)
 def decode_token(self,i):return Flat.decode_token(self,i)


def stock(proxy,ids,fallback):
 ids=list(ids);selected=Flat.clause_content_ids(proxy,ids)
 if fallback and not selected:return ids
 return selected


def source(codec,ids,text,scope):
 if text is None:return Sidecar(codec,ids,None,'presented_only',scope)
 require(tuple(Flat.encode_text(None,text))==tuple(ids),'actual full source native BPE')
 return Sidecar(codec,ids,text.encode(),'flat_prefix',scope)


def new_content(codec,ids,text,scope):
 side=source(codec,ids,text,scope);x=select(side,side.ticket_fixture(),Flat.CONTENT_STOP)
 require(all(side.ids[i]==v for i,v in zip(x.sites,x.ids)),'unchanged observed physical BPE sites')
 return x


def support(ids):return ReadoutMath.compute_cortical_sdr2048(list(ids),normalize=False)>0

def delta(a,b):
 return {'retained_columns':int((a&b).sum()),'added_columns':int((~a&b).sum()),'removed_columns':int((a&~b).sum()),'before_columns':int(a.sum()),'after_columns':int(b.sum())}


def compare_source(codec,proxy,ids,text,scope,fallback,actual=None):
 st=stock(proxy,ids,fallback);r=new_content(codec,ids,text,scope);whole=list(r.ids)
 if actual is not None:require(st==actual,'actual native filter parity')
 c={'status':r.status,'stock_ids':st,'whole_ids':whole,'all_ids':list(ids),'logical_words':[w.text for w in r.words if w.classification=='logical'],
    'eligible_word_count':sum(w.classification in ('content','logical')for w in r.words),'whole_positions':list(r.sites),'changed':st!=whole,
    'ambiguous_words':[w.text for w in r.words if w.classification=='ambiguous_support']}
 c['whole_vs_stock_SDR']=delta(support(st),support(whole))if r.status=='COMPLETE'else None
 c['all_vs_stock_SDR']=delta(support(st),support(ids))
 return c


def get_native_checkpoint(path,expected_meta):
 require(path.stat().st_size==expected_meta['file_bytes']and fsha(path)==expected_meta['file_sha'],'exact actual checkpoint bytes')
 p=torch.load(path,map_location='cpu',weights_only=True,mmap=True);state=p['state'];require(data_sha256(state)==expected_meta['state_sha'],'exact actual complete owner checkpoint state')
 a=state['core']['dendritic_plateau_readout']['attributes'];return {k:a[k].detach().clone()for k in FIELDS}


def actual_replay(codec,proxy,owner_path):
 train=json.load(open(owner_path/'train.json'));packet=json.load(open(owner_path/'teacher_A.json'));rows=ledger(owner_path/'train.jsonl.gz',train['native_ledger']);teachers={r['occurrence']:r for r in packet['rows']}
 writes=[x for x in rows if x['stage']=='ca3_write'];qevents=[x for x in rows if x['stage']=='train_query'];require(len(writes)==len(qevents)==36,'36 actual native writes and query receipts')
 initial=get_native_checkpoint(owner_path/'initial.pt',train['initial']);post=get_native_checkpoint(owner_path/'postA.pt',train['postA']);banks={m:Bank(initial)for m in MODES}
 counts=collections.Counter();details=[];phase=[]
 for i,(w,q)in enumerate(zip(writes,qevents)):
  k=w['key'];T=teachers[k];require(q['key']==k and q['source_ids']==T['prompt_ids'] and w['full_teacher_ids']==T['target_ids'] and T['target_ids'][-1]==EOS and EOS not in T['target_ids'][:-1],'actual source+full teacher/EOS identity')
  source_a=compare_source(codec,proxy,T['prompt_ids'],T['prompt'],f'{i}/teacher-source',True,w['stimulus_ids'])
  response=compare_source(codec,proxy,T['target_ids'][:-1],T['target_text'],f'{i}/teacher-content',True,w['response_content_ids'])
  require(source_a['status']==response['status']=='COMPLETE','actual trained fixture whole-span representability')
  counts['actual_writes']+=1;counts['actual_stock_filtered_response']+=int(w['content_filtered']);counts['full_teacher_EOS_unchanged']+=1
  # Opal is identified only in observed TEACHER content, not queried in free.
  full=T['target_ids'][:-1];actual=w['response_content_ids'];proposed=response['whole_ids']
  opal_full=sum(x in (1034,282) for x in full);opal_stock=sum(x in (1034,282) for x in actual);opal_whole=sum(x in (1034,282)for x in proposed)
  counts['opal_full_pieces']+=opal_full;counts['opal_stock_pieces']+=opal_stock;counts['opal_whole_pieces']+=opal_whole
  counts['opal_pieces_restored']+=opal_whole-opal_stock;counts['writes_opal_pieces_restored']+=int(opal_whole>opal_stock)
  qvec=decode_tensor(w['q']);entry={}
  for m in MODES:
   sids=source_a['stock_ids']if m=='stock'else source_a['whole_ids']if m=='whole'else source_a['all_ids']
   rids=response['stock_ids']if m=='stock'else response['whole_ids']if m=='whole'else response['all_ids']
   b=banks[m];before_count=len(b.w_ca3_attractors);usage=b.sdr_column_usage.clone()
   if m=='stock':require(data_sha256(b.w_ca3_attractors)==w['bank_before'],'stock exact captured pre-pole bank SHA')
   row=ReadoutBanks._imprint_ca3_pole(b,qvec,sids,rids,w['gain']);support_union=support(sids)|support(rids)
   require(torch.equal(b.sdr_column_usage-usage,support_union.float()*.25),'actual native usage increment exact')
   require(row==w['selected']and len(b.w_ca3_attractors)==w['n_after']and before_count==w['n_before'] and tsha(b.w_ca3_attractors[row])==w['pole_after']['sha256'],'captured fixed-q pole allocation identical')
   if m=='stock':
    require(tsha(b.w_ca3_sdr[row])==w['sdr_after']['sha256']and float(b.w_ca3_salience[row])==w['salience_after']and data_sha256(b.w_ca3_attractors)==w['bank_after'],'stock actual captured row and bank SHA exact')
    counts['stock_actual_row_exact']+=1
   entry[m]={'row':row,'sdr_sha':tsha(b.w_ca3_sdr[row]),'usage_sha':tsha(b.sdr_column_usage),'increment':float((b.sdr_column_usage-usage).sum()),'support':int(support_union.sum()),'source_ids':sids,'response_content_ids':rids}
  counts['fixed_q_row_allocations_all_arms_exact']+=1
  counts['whole_row_sdr_differs_vs_stock']+=int(entry['whole']['sdr_sha']!=entry['stock']['sdr_sha'])
  counts['whole_usage_differs_vs_stock']+=int(entry['whole']['usage_sha']!=entry['stock']['usage_sha'])
  query=[]
  for j,ev in enumerate(q['events']):
   if ev['stage']!='primary_filter':continue
   rr=compare_source(codec,proxy,ev['input'],None,f'{i}/actual-train-clause/{j}',False,ev['selected']);query.append(rr);counts['actual_train_clause_filter_exact']+=1;counts['actual_train_clause_whole_changed']+=int(rr['changed'])
   phase.append(rr)
  details.append({'wave':w['wave'],'key':k,'task':T['task'],'actual_full_teacher_ids':T['target_ids'],'source_content':source_a,'response_content':response,'opal_stock':opal_stock,'opal_whole':opal_whole,'opal_full':opal_full,'native':entry,'actual_source_clause_filters':query})
 require(all(torch.equal(getattr(banks['stock'],k),post[k])for k in FIELDS),'actual postA native four-bank final exact replay')
 counts['stock_postA_fields_exact']=4
 final={}
 for m,b in banks.items():
  require(torch.equal(b.w_ca3_attractors,banks['stock'].w_ca3_attractors) and torch.equal(b.w_ca3_salience,banks['stock'].w_ca3_salience),'fixed actual q and gain preserve pole/salience')
  final[m]={'rows':len(b.w_ca3_attractors),'usage_total_delta':float((b.sdr_column_usage-initial['sdr_column_usage']).sum()),
            'usage_used_columns':int((b.sdr_column_usage>initial['sdr_column_usage']).sum()),
            'sdr_rows_sha':tsha(b.w_ca3_sdr),'usage_sha':tsha(b.sdr_column_usage),
            'rows_with_SDR_bytes_changed_vs_stock':sum(not torch.equal(z,x)for z,x in zip(b.w_ca3_sdr,banks['stock'].w_ca3_sdr)),
            'usage_columns_changed_vs_stock':int((b.sdr_column_usage!=banks['stock'].sdr_column_usage).sum())}
 # Distinct relative-order teacher labels with same exact BPE multiset: whole
 # retains order of actual observed IDs, native hashed SDR remains a set.
 aliases=[]
 for a,b in itertools.combinations(packet['rows'],2):
  if a['task']!=b['task']or a['task']!='relative_order' or a['target_ids']==b['target_ids'] or sorted(a['target_ids'])!=sorted(b['target_ids']):continue
  u=new_content(codec,a['target_ids'][:-1],a['target_text'],'alias-a');v=new_content(codec,b['target_ids'][:-1],b['target_text'],'alias-b')
  require(u.status==v.status=='COMPLETE','relative order source shape')
  aliases.append({'a':a['occurrence'],'b':b['occurrence'],'whole_order_distinct':u.ids!=v.ids,'same_native_support':torch.equal(support(u.ids),support(v.ids))})
 return {'counts':dict(counts),'final_native_bank_component':final,'writes':details,'order_alias_controls':aliases}


def actual_free(codec,proxy,path):
 meta=json.load(open(path/'postA.free.json'));require(meta['completed']==75 and meta['target_input'] is False,'complete source-only actual postA panel')
 rows=ledger(path/'postA.native.jsonl.gz',meta['native_ledger']);c=collections.Counter();details=[]
 for x in rows:
  if x['stage']!='native_free':continue
  c['actual_free_source_cases']+=1;require(x['restore_sha']==meta['checkpoint']['state_sha'],'actual owner restore receipt')
  for j,e in enumerate(x['actual']['physical_source_events']):
   if e['stage']!='primary_filter':continue
   # Only actual source-clause input and stock selected IDs, no oracle/target
   r=compare_source(codec,proxy,e['input'],None,x['case']+f'/clause/{j}',False,e['selected'])
   c['actual_free_clause_filter_exact']+=1;c['actual_free_whole_changed']+=int(r['changed']);c[r['status']]+=1
   if r['whole_vs_stock_SDR'] is not None:c['whole_added_SDR_columns']+=r['whole_vs_stock_SDR']['added_columns'];c['whole_removed_SDR_columns']+=r['whole_vs_stock_SDR']['removed_columns']
   details.append({'case':x['case'],'actual_clause_index':j,'selection':r})
 require(c['actual_free_source_cases']==75,'complete source-only case coverage')
 return {'counts':dict(c),'clauses':details}


def p87_fixture(codec,proxy,p87):
 teachers=json.load(open(p87/'teacher.json'));free=json.load(open(p87/'free.json'));c=collections.Counter();freecount=collections.Counter()
 require(len(teachers)==288 and len(free)==1800,'fixed P87 source fixture inventory')
 for i,row in enumerate(teachers):
  require(row['target_ids'][-1]==EOS and EOS not in row['target_ids'][:-1],'fixture complete teacher EOS')
  for field,ids,txt in [('source',row['prompt_ids'],row['prompt']),('teacher_content',row['target_ids'][:-1],row['target_text'])]:
   r=compare_source(codec,proxy,ids,txt,f'fixture/{i}/{field}',True);c[field+'_n']+=1;c[field+'_'+r['status']]+=1;c[field+'_changed']+=int(r['changed'])
 # Strictly source-only prompts, no target fields allowed in free fixture.
 for i,row in enumerate(free):
  require(set(row)=={'case','owner','prompt','prompt_ids','stage'},'source-only free fixture schema')
  r=compare_source(codec,proxy,row['prompt_ids'],row['prompt'],f'free-fixture/{i}',False);freecount['n']+=1;freecount[r['status']]+=1;freecount['changed']+=int(r['changed'])
 return {'teacher_fixture_counts':dict(c),'free_prompt_only_counts':dict(freecount)}


def held(codec,proxy):
 # Import exact P73 frozen source fixtures under unique module name. Actual
 # UTF8 bytes+token IDs from native tokenizer; no role or answer inference.
 p=Path(sidecar.__file__).with_name('run.py');spec=importlib.util.spec_from_file_location('p73_panel_for_p96',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 c=collections.Counter();out=[]
 for i,text in enumerate(m.HELD):
  for mode in ('exact','flat_prefix'):
   ids=m.native_encode(text,mode);s=Sidecar(codec,ids,text.encode(),mode,f'held/{i}/{mode}');r=select(s,s.ticket_fixture(),Flat.CONTENT_STOP)
   st=stock(proxy,ids,False);c['n']+=1;c[r.status]+=1;c['changed']+=int(tuple(st)!=r.ids)
   out.append({'text':text,'mode':mode,'status':r.status,'stock_ids':st,'whole_ids':r.ids,'all_ids':ids,
               'words':[{'text':w.text,'classification':w.classification,'support_ids':w.support_ids,'aligned':w.aligned_literal}for w in r.words]})
 # Explicit logical words, opal in mixed source text, and unrelated BPE
 # punctuation overlap. No semantic parser or alternative ID allocation.
 for text in ('not opal before blue','opal after opal sapphire','yes no and or','42 A1','John\'s not opal','Ира не Лев'):
  ids=Flat.encode_text(None,text);r=new_content(codec,ids,text,'extra/'+sha(text.encode())[:8]);c['explicit_controls_'+r.status]+=1
  out.append({'text':text,'mode':'flat_prefix','status':r.status,'stock_ids':stock(proxy,ids,False),'whole_ids':r.ids,'all_ids':ids,
              'words':[{'text':w.text,'classification':w.classification,'support_ids':w.support_ids,'aligned':w.aligned_literal}for w in r.words]})
 return {'counts':dict(c),'rows':out}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('p89',type=Path);p.add_argument('p87',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 files={k:a.p89/k for k in ('train.jsonl.gz','teacher_A.json','train.json','postA.native.jsonl.gz','postA.free.json','initial.pt','postA.pt')};files.update({'p87_teacher':a.p87/'teacher.json','p87_free':a.p87/'free.json','native_flat':Path(fm.__file__),'native_banks':Path(bm.__file__),'native_math':Path(rm.__file__),'p73':Path(sidecar.__file__)})
 for k,path in files.items():require(fsha(path)==PINS[k],k+' hash')
 codec=Codec(a.assets/'vocab.json',a.assets/'merges.txt');nt._init_bpe_worker(str(a.assets/'vocab.json'),str(a.assets/'merges.txt'));proxy=StockProxy(codec)
 result={'scope':'actual immutable P89 training/query content filter audit and captured-fixed-q isolated native CA3 writer replay; no live reindex/training, source authority or learned gain','pins':PINS,'logical_controls':sorted(LOGICAL),
      'actual_train':actual_replay(codec,proxy,a.p89),'actual_free_source_only':actual_free(codec,proxy,a.p89),'p87_fixture':p87_fixture(codec,proxy,a.p87),'held_unicode':held(codec,proxy)}
 a.out.write_text(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
