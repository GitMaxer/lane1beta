"""Exact current empty-frontier no-drive admission; no router/event authority."""
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y557.plan import verify,check_state,pending,choices,propose,transition
from experiments.knowledge_core_unification.yellow.y558.run import safety

def require(ok,msg):
 if not ok:raise ValueError(msg)

def pin(v):return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)

def cert(p,s,ch,mode,group,source_pin,h_sha):
 """Use fresh actual same-current group pin, not a cached authorization.
 Group must have been measured by caller synchronously before this pure call.
 """
 verify(p);check_state(p,s);safe=safety(ch);require(ch['tick']==s.next_tick-1,'current chemistry clock');require(source_pin==p.source_pin and h_sha==p.h_sha,'source and independent h pins')
 require(set(group)=={'sha','weight','rng','clock','snapshot_sha','source_unchanged','same_life'} and all(pin(group[k]) for k in ('sha','weight','rng','snapshot_sha')) and list(group['clock'])==[s.next_tick-1]*2 and group['source_unchanged'] is True and group['same_life'] is True,'live full group and snapshot scope')
 limit=pending(p,s);require(not limit['terminal'],'terminal proof requires stopping, not a stock tick')
 specs=choices(p,s,safe);require(not specs,'nonempty pre-router choice frontier: cannot bypass shadow')
 d=propose(p,s,safe,(),mode)
 body=dict(plan=p.identity,route_state=asdict(s),pre_chemistry=ch,group=group,source_pin=source_pin,h_sha=h_sha,pending=limit,decision=d,scope='empty_legal_frontier_no_drive_only',physical_authority=False)
 return dict(body,sha=digest(body))

def verify_cert(c,p,s,ch,mode,group,source_pin,h_sha):
 require(c['sha']==digest({k:v for k,v in c.items() if k!='sha'}) and c['physical_authority'] is False,'exact no-authority certificate')
 require(digest(c)==digest(cert(p,s,ch,mode,group,source_pin,h_sha)),'stale source/current state/chem/root certificate')
 return True

def admit_actual(c,p,s,ch,mode,group,source_pin,h_sha,raw,*,tonic_units):
 """Replay actual ordinary stock no-drive receipt, never infer an event.
 Last actual full-group check and source proof are independently observed by caller.
 """
 verify_cert(c,p,s,ch,mode,group,source_pin,h_sha);r=raw['receipt'];require(digest(r['decision'])==digest(c['decision']) and tonic_units==0 and type(tonic_units) is int,'only stock no drive may commit')
 require(not any(r['qualified']) and all(v is None for v in r['readback']),'no factual branch custody')
 for d in r['deliveries']:
  if d is not None:require(F(*d['mass'])==0 and not np.any(unpack(d['realized'])) and not np.any(unpack(d['configured'])),'no actual positive drive')
 ns,actual=transition(p,s,c['decision'],r['deliveries'],r['frame'],r['readback']);require(digest(actual)==digest(r) and ns.cursor==s.cursor and ns.spent==s.spent and ns.index==s.index+1 and ns.next_tick==s.next_tick+1,'actual zero-drive state advance, not skipped physical time')
 return ns
