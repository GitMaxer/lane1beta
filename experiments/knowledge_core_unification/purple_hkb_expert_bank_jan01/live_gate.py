"""Detached non-authoritative expert gate; fail closed when source support changes."""
from expert import util,score_bank
from panel import verifyrow,full_source
from world import descriptor_key
from factor import sha

def issue(train,cal,train_pin,cal_pin,locked,query_world,row,expected_lock_sha):
 def refusal(reason):return dict(version='purple.expert-cue.v1',status=reason,winner=None,source_authority=False,execution_permitted=False)
 try:
  if sha(locked)!=expected_lock_sha or sha(train_pin)!=locked['train_lineage_sha'] or sha(cal_pin)!=locked['cal_lineage_sha']:return refusal('untrusted_policy_or_lineage')
  if not util.lineage_live(train,train_pin) or not util.lineage_live(cal,cal_pin):return refusal('training_or_calibration_source_changed')
  body=query_world['interface'];body._source_ready();st=body._state();verifyrow(query_world,row);f=row['factor'];reg=query_world['registry'];bank=query_world['banks'][f];raw=set()
  for pin,obs in body.owner._active.values():
   assert body.owner._atlas.current(body.owner._owner,pin)
   if obs.chart_key==(*reg,f'{f}-descriptor') and obs.present:raw.add(obs.left)
  if raw!=set(bank):return refusal('incomplete_descriptor_roster')
  for ident,(val,pins) in bank.items():
   a=full_source(body.owner,descriptor_key(reg,f,ident));assert a.evidence.status=='observed' and a.paired.rows==val.rows and a.evidence.pins==pins
  outcome=score_bank(bank,row['field'],locked['modes']['dual'][f]);body._source_ready()
  if st!=body._state() or not util.lineage_live(train,train_pin) or not util.lineage_live(cal,cal_pin):return refusal('source_changed_during_scoring')
  return dict(version='purple.expert-cue.v1',owner=body._namespace(),state=st,policy_sha=expected_lock_sha,marker_sha=sha(row['field'].rows),marker_pins=row['pins'],factor=f,**outcome,source_authority=False,execution_permitted=False)
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return refusal('source_or_policy_unqualified')
