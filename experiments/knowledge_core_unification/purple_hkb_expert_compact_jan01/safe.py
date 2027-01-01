"""Explicit source validation, identical behavior with optimized Python."""
from factor import sha,FACTORS
from world import descriptor_key,FACETS
from lineage import full,factor
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import _probe
EXPECTED_POLICY='5349bb73d8cb26d4fe8a139ce71d50680592a1e683666452ce16900e76f1a574'

def forward_keys(body,reg):
 out=set();g=body.gate
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale source receipt')
  for p in body.owner._keys(row):
   if factor(p,reg) and p[4]==body.owner.roles[p[3]][0]:out.add(p)
 expected={p for p,v in g.incidence.postings.items() if v and factor(p,reg) and p[4]==body.owner.roles[p[3]][0]};require(out==expected,'incomplete forward inventory');return out

def verify_world(w):
 body=w['interface'];reg=w['registry'];body._source_ready();st=body._state();require(st[1] is not None,'source memory pending');required=set()
 for f,bank in w['banks'].items():
  require(f in FACTORS,'unknown factor')
  for ident,(val,pins) in bank.items():
   k=descriptor_key(reg,f,ident);required.add(k[:-1]);a=full(body.owner,k);require(a.evidence.status=='observed' and a.paired.rows==val.rows and a.evidence.pins==pins and a.paired.mask==sum(1<<j for j in FACETS) and not a.conflict_mask and not a.insufficient_mask,'unqualified descriptor proof')
 require(set(w['banks'])==set(FACTORS),'omitted factor')
 for r in w['rows']:
  require(r['factor'] in FACTORS,'unknown marker factor');k=r['key'];require(k[:3]==reg and k[3]==r['factor']+'-input','marker type');required.add(k[:-1]);a=full(body.owner,k);require(a.evidence.status=='observed' and a.paired.rows==r['field'].rows and a.evidence.pins==r['pins'],'marker proof mismatch')
  if r['label'] is not None:
   k=r['supervision'];require(k is not None and k[:3]==reg and k[3]==r['factor']+'-supervision','missing typed supervision');required.add(k[:-1]);s=full(body.owner,k);require(s.evidence.status=='observed' and s.evidence.identity==r['label'] and s.paired.rows==a.paired.rows,'unqualified supervision identity');require(s.evidence.pins==r['supervision_pins'] and len(s.evidence.pins)>=2,'supervision receipt mismatch')
  else:require(r['supervision'] is None and not r['supervision_pins'],'unexpected negative supervision')
 require(required==forward_keys(body,reg),'omitted or extra relevant source records');require(body._state()==st,'source changed during proof');return True

def lineage_records(worlds):
 out=[]
 for w in worlds:
  verify_world(w);s=w['interface'];desc=[(f,k,p,sha(v.rows)) for f,bank in w['banks'].items() for k,(v,p) in bank.items()];examples=[(r['key'],r['pins'],r['supervision'],r['supervision_pins'],r['label'],sha(r['field'].rows)) for r in w['rows'] if r['label'] is not None];out.append(dict(seed=w['seed'],owner=s._namespace(),state=s._state(),descriptors=desc,examples=examples))
 return out

def verify_policy(train,cal,locked):
 require(type(locked)is dict and sha(locked['locked'])==locked['sha256']==EXPECTED_POLICY,'untrusted policy');p=locked['locked'];a=lineage_records(train);c=lineage_records(cal);require(sha(a)==p['train_lineage_sha'] and sha(c)==p['cal_lineage_sha'],'source lineage mismatch');return p

def refuse(reason):return dict(status=reason,winner=None,source_authority=False,execution_permitted=False)

def safe_authorize(train,cal,locked):
 try:return dict(status='source_policy_verified',policy_sha=sha(verify_policy(train,cal,locked)),source_authority=False,execution_permitted=False)
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return refuse('unqualified_policy_or_source')

def legacy_issue(train,cal,train_pin,cal_pin,locked,query_world,row,expected_lock_sha):
 """Explicit-refusal replacement for Wave14 full-live-gate signature.
 Uses actual exact source roster, does not trust caller's descriptor subset.
 """
 try:
  require(expected_lock_sha==EXPECTED_POLICY and sha(locked)==expected_lock_sha,'untrusted policy');require(sha(train_pin)==locked['train_lineage_sha'] and sha(cal_pin)==locked['cal_lineage_sha'],'untrusted lineage');p=verify_policy(train,cal,dict(locked=locked,sha256=expected_lock_sha));body=query_world['interface'];reg=query_world['registry'];from lineage import query
  out=query(body,reg,reg[0],7,('content','content2'),row,p,{'context':True,'role':True});verify_policy(train,cal,dict(locked=locked,sha256=expected_lock_sha));return out
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return refuse('unqualified_policy_or_source')
