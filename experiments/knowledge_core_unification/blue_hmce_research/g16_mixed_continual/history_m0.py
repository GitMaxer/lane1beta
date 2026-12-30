"""Strict immutable observed M0 source-cue prefix, current owner not historical stamps."""
import collections,hashlib,json
from pathlib import Path
FULL_V22_SHA='335a2b6fc46f67eca1f606611a9ab45c8d28f8329c8f7dba1569c68ca88e196e'
PREFIX_SHA='ebd04b05af1b9884d65a953e2c49caabf470a746765be182263820e1c29502d1'
PREFIX_BYTES=49770326;PREFIX_LINES=1331
INIT_OWNER='362948119f617af5cb687ec20bdf14fbec4cbb96b7e078691f71f7d8993a531f'
INIT_W='7a3e6cc010dac434bf534593b81bd3c8eec7e0316c715c360dc697a8929632ff'
A_OWNER_RAW='627b12e8e60e58afe2242738ce9e47ef9c1c269db5165110f4be7a8fd6b75d45'
A_W='b6fcf44816becbc9755f55bec78647033d3a7bbb31c4d112f5a3ea48553d5f14'
A_SIDE='ce4ec0fee1d6bc9a56641384290bd147cf12a2c4d8630c0da9b24686b8703049'
A_CLOCK=720
def req(v,m):
 if not v:raise RuntimeError(m)
def h(r):return hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def selected(r):
 # Metadata only: current study wrapper, original top-level mirror arm
 # label. Full native source/CA3/W/physical/score receipts remain. Historical
 # post-trained raw owner may contain process-local or wall stamps; current
 # real owner is separately frozen and exact throughout the B forks.
 stage=r['stage'];z={k:v for k,v in r.items()if k not in ('arm','mapping','native_mode','study_stage','branch','inside_read_W','rng_after')}
 if stage=='panel' and r['tag']!='pre':z.pop('owner_after',None)
 if stage=='arm_terminal':z.pop('owner',None)
 if 'events'in z:z['events']=[{k:v for k,v in x.items()if k!='caller'}for x in z['events']]
 return stage,h(z)
class HistoricalM0:
 def __init__(self,path):
  self.expected=collections.defaultdict(list);self.actual=collections.defaultdict(list);self.start=None;self.old_terminal=None
  dg=hashlib.sha256();n=z=0
  for l in Path(path).open('rb'):
   r=json.loads(l);dg.update(l);n+=1;z+=len(l)
   if r['stage']=='start':
    self.start=r;req(r['seed']==4073 and r['owner']==INIT_OWNER and r['W']==INIT_W,'exact frozen historical pristine owner/W')
   elif r.get('arm')=='M0-source_cue':
    if r['stage']=='arm_restored':break
    k,v=selected(r);self.expected[k].append(v)
    if r['stage']=='arm_terminal':self.old_terminal=r
  req(n==PREFIX_LINES and z==PREFIX_BYTES and dg.hexdigest()==PREFIX_SHA and self.old_terminal and self.old_terminal['status']=='COMPLETE','exact immutable historical M0 prefix')
  sm=self.old_terminal['summary'];req(sm['complete_acquired_links']==8 and len(sm['complete_distinct_role_identities'])==4 and all(x['pre_eventful_wrong']==x['strict_acquired']==x['post_exact']==8 for x in sm['strata'].values()),'historical M0 actually acquired all32')
 def observe(self,r):
  k,v=selected(r);self.actual[k].append(v)
 def result(self,owner,W,tick,side):
  stats={}
  for k,x in self.expected.items():
   y=self.actual[k];stats[k]=dict(expected=len(x),actual=len(y),exact=sum(a==b for a,b in zip(x,y)),expected_sha=h(x),actual_sha=h(y))
  qualified=all(x['expected']==x['actual']==x['exact']for x in stats.values())and set(self.expected)==set(self.actual)and W==A_W and tick==A_CLOCK and side==A_SIDE
  return dict(historical_prefix_sha=PREFIX_SHA,observed_only=True,all_observed_receipts_exact=qualified,stages=stats,historical_acquired_raw_owner=A_OWNER_RAW,current_acquired_raw_owner=owner,historical_raw_owner_equal=owner==A_OWNER_RAW,W=W,tick=tick,sidecar=side)
