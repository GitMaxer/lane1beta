"""Read-only exact historical control observations; not historical raw owner equality."""
import hashlib,json,collections
from pathlib import Path
from prior_ordered_reference import Reference,h,without_caller
RAW_SHA='8e5c17c627202ed1e2a8d0e2cdb577a95d2f081b1458e1af40e482971c7da4e1'
CONTROL_NAMES=('fixed_1plus1','fixed_2plus0')
def require(c,m):
 if not c:raise RuntimeError(m)
def control_signature(r):
 fields=('arm','dedup_mode','key','split','group','bits','expected','exact','actual','ranks','receipts','chronology','filter','prep_options','W_after','sidecar_after','ledger_after','parity_sha','ledger_route','repeat_exact_bpe','committed_first_read','read_route_proof','qualified_route','qualified_physical_authority','window_policy','window_cap','inside_read_W')
 return h(dict({k:r[k]for k in fields},events=without_caller(r['events']),actual_window_policy=[{k:v for k,v in row.items()if k not in ('continuity_receipt','arm_plan')}for row in r['actual_window_policy']]))
class ContinuityReference(Reference):
 def __init__(self,prior,window_prior):
  super().__init__(prior)
  self.control_expected=collections.defaultdict(dict);self.control_actual=collections.defaultdict(dict);dg=hashlib.sha256();terminal=None
  for line in Path(window_prior).open('rb'):
   dg.update(line);r=json.loads(line)
   if r['stage']=='panel' and r.get('arm')in CONTROL_NAMES:
    arm=r['arm'];require(r['key']not in self.control_expected[arm],'unique raw historical control')
    self.control_expected[arm][r['key']]=control_signature(r)
   if r['stage']=='terminal':terminal=r
  require(dg.hexdigest()==RAW_SHA and terminal['status']=='READ_WINDOW_DIAGNOSTIC_COMPLETE' and not terminal['release_permitted'] and set(self.control_expected)==set(CONTROL_NAMES)and all(len(z)==24 for z in self.control_expected.values()),'exact finalized historical controls')
 def observe(self,r):
  super().observe(r)
  if r['stage']=='panel' and r.get('arm') in CONTROL_NAMES:
   arm=r['arm'];require(r['key']not in self.control_actual[arm],'unique current actual control')
   self.control_actual[arm][r['key']]=control_signature(r)
 def control_result(self):
  stats={}
  for k,x in self.control_expected.items():
   y=self.control_actual[k]
   stats[k]=dict(expected=len(x),actual=len(y),exact=sum(y.get(key)==v for key,v in x.items()),expected_sha=h(x),actual_sha=h(y))
  return dict(reference_raw_sha=RAW_SHA,observed_only=True,controls=stats,all_historical_control_observations_exact=all(z['expected']==z['actual']==z['exact']==24 for z in stats.values()),historical_raw_owner_equality_not_required=True)
