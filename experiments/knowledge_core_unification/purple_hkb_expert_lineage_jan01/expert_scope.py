"""Per-expert provenance partition; shared calibrated factor admission remains atomic."""
from factor import sha,FACTORS
from lineage import factor,full,Capability
from world import descriptor_key

def issue_scopes(train,cal,cap):
 # The old/digital-drift experts fit separate positive examples; all training and
 # calibration negatives/positives participate in the common threshold policy.
 # Only digest references retained; no raw markers/fields/receipts copied.
 scopes={f:{'old':{},'drift':{},'common_policy':{}} for f in FACTORS}
 names={body._namespace():name for name,body,reg in cap.items}
 for split,worlds in [('train',train),('cal',cal)]:
  for w in worlds:
   name=names[w['interface']._namespace()];reg=w['registry'];source=w['interface'].owner
   for f in FACTORS:
    for ident,(val,pins) in w['banks'][f].items():
     k=descriptor_key(reg,f,ident)[:-1];ref=(name,sha(k));h=cap.refs[name][k]
     scopes[f]['common_policy'][ref]=h
     if split=='train':
      for expert in ('old','drift'):scopes[f][expert][ref]=h
   for r in w['rows']:
    f=r['factor'];prefixes=[r['key'][:-1]]
    if r['supervision'] is not None:prefixes.append(r['supervision'][:-1])
    for k in prefixes:
     ref=(name,sha(k));h=cap.refs[name][k];scopes[f]['common_policy'][ref]=h
     if split=='train' and r['label'] is not None:scopes[f][r['domain']][ref]=h
 return scopes

def scoped_status(scopes,cap):
 # An exact old expert fit may remain current when only shifted evidence is revoked;
 # common factor policy still retires, and no isolated expert is allowed to answer.
 changed={(name,key) for name,f,key,old,new in cap.invalid};new_factors={f for name,f,key,old,new in cap.invalid if old is None and new is not None};out={}
 for f,groups in scopes.items():
  valid=cap.validity()[f];out[f]={group:dict(unchanged=not (set(refs)&changed) and f not in new_factors and (valid if group=='common_policy' else True),count=len(refs),issued_sha=sha(sorted(refs.items()))) for group,refs in groups.items()};out[f]['admission_current']=valid
 return out
