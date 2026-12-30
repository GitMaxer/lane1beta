"""Fixed exposed G13e ordered prefix, observed source/teacher/W parity only."""
import hashlib,json
from collections import defaultdict
from pathlib import Path
FULL_RAW_SHA='10f5eaecabbe645b128b20341781cc96ca3a120dd011754a0c2aeb184c5ef6a5'
PREFIX_SHA='0d33f33682e52aa2c7021004f09f52e1d1049508b600e8204a3fbbfd08e53d01'
PREFIX_LINES=343
PREFIX_BYTES=58159778
EXPECTED_W='a8e925d6b2bc89442b8431ba284bb8f48e87fb612a67f1ca2c43dd20dcecf73c'
EXPECTED_TICK=528
HISTORICAL_OWNER='eda300c88bd51e152852a4d141bb85ed62542d1db0a71d20386d7d356a4dd2a5'
def req(v,m):
 if not v:raise RuntimeError(m)
def canonical(r):return json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def h(r):return hashlib.sha256(canonical(r)).hexdigest()
def without_caller(events):return [{k:v for k,v in x.items()if k!='caller'}for x in events]
def chosen(r):
 stage=r['stage']
 if stage=='start':return stage,{k:v for k,v in r.items()if k!='arms'}
 if stage=='memory_admission_terminal':return stage,{k:v for k,v in r.items()if k!='owner'}
 if stage=='common_acquired_snapshot':return stage,{k:v for k,v in r.items()if k not in ('owner','snapshot_sha')}
 if stage=='lesson_complete' and r['arm']=='ordered':return stage,dict(r,events=without_caller(r['events']))
 if stage=='panel' and r['arm'] in ('baseline_ordered','baseline_query_last','ordered_natural'):
  # Exclude historical owner hash, preserve actual semantic/source/physical
  # arrays. Original donor's own parity signature excludes instrumentation caller.
  fields=('arm','dedup_mode','key','split','group','bits','expected','exact','actual','ranks','receipts','chronology','filter','prep_options','W_after','sidecar_after','ledger_after','parity_sha','ledger_route','repeat_exact_bpe','committed_first_read','read_route_proof','qualified_route','qualified_physical_authority')
  return 'panel:'+r['arm'],dict({k:r[k]for k in fields},events=without_caller(r['events']))
 return None
class Reference:
 def __init__(self,path):
  self.expected=defaultdict(list);self.actual=defaultdict(list);n=0;z=0;dig=hashlib.sha256();self.old_terminal=None
  full=hashlib.sha256()
  with Path(path).open('rb')as f:
   for b in iter(lambda:f.read(1<<20),b''):full.update(b)
  req(full.hexdigest()==FULL_RAW_SHA,'exact finalized immutable original G13e raw')
  for line in Path(path).open('rb'):
   r=json.loads(line);n+=1;z+=len(line);dig.update(line)
   item=chosen(r)
   if item:self.expected[item[0]].append(h(item[1]))
   if r['stage']=='arm_terminal'and r['arm']=='ordered':self.old_terminal=r;break
  req(n==PREFIX_LINES and z==PREFIX_BYTES and dig.hexdigest()==PREFIX_SHA and self.old_terminal and self.old_terminal['status']=='COMPLETE'and self.old_terminal['W']==EXPECTED_W and self.old_terminal['train_ticks']==EXPECTED_TICK and self.old_terminal['lessons']==48,'exact previously exposed donor ordered prefix')
 def observe(self,r):
  item=chosen(r)
  if item:self.actual[item[0]].append(h(item[1]))
 def result(self,postW,posttick,postowner):
  out={}
  for k,x in self.expected.items():
   y=self.actual[k];out[k]=dict(expected=len(x),actual=len(y),exact=sum(a==b for a,b in zip(x,y)),prior_sha=h(x),current_sha=h(y))
  good=all(r['expected']==r['actual']==r['exact']for r in out.values())and set(self.expected)==set(self.actual) and postW==EXPECTED_W and posttick==EXPECTED_TICK
  return dict(prior_ordered_prefix_sha=PREFIX_SHA,prior_full_raw_sha=FULL_RAW_SHA,observed_only=True,all_observed_receipts_exact=good,stages=out,historical_trained_owner=HISTORICAL_OWNER,current_trained_owner=postowner,historical_raw_owner_equal=postowner==HISTORICAL_OWNER,exact_current_within_run_required=True,W=postW,tick=posttick,independent_efficacy=False)
