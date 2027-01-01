"""Prospective current residual, no future baseline labels."""
import numpy as np
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y485.online import unpack,unpair

def eligible(q,m,l):
 _,seen=validate(q,m,l);pending=(q.packet.h()>0)&~seen;ids=np.flatnonzero(pending.any(1))
 if len(ids)!=1:return None
 i=int(ids[0]);need(np.array_equal(pending[i],q.packet.h()[i]>0),'remaining literal original facet must be whole, no split');return i

def trigger_ok(p,s,g,facet,chosen,candidates):
 if chosen is not None or len(candidates)!=1:return False
 c=candidates[0];z=g.facet_zone[facet];rr=c['raw']['receipt'];
 if list(c['subset'])!=[z] or c['status']!='refused' or rr['reason'][z]!='missing_current_event':return False
 d=rr['deliveries'][z];measured=c['raw']['measured_branch'][z]
 if d is None or d['status']!='exact' or measured is None:return False
 u=unpack(d['realized']).reshape(-1);want=u[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);return bool(np.any(u>0) and np.max(abs(np.asarray(measured)-want))<=p.branch_tol and unpair(d['mass'])==unpair(p.batches[z][s.cursor[z]].mass))

def seal(panel,cur):
 body(panel);need(panel['tick']==cur['clock'][0]+1 and cur['clock']==[panel['tick']-1]*2 and 0<panel['requested_coordinates']<=4,'one prior whole original facet current scope');common=dict(panel_sha=panel['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=panel['tick'],physical_authority=False,actual_commit_required=True);cs=panel['candidates'] if panel['status']=='complete_nominal_proposal_panel' else [];need(len({a['zone'] for a in cs})==len(cs) and all(a['physical_authority'] is False for a in cs),'complete distinct prior nominal offers only');return stamp(dict(common,status=panel['status'],ordered=[stamp(dict(common,selected=a)) for a in cs]))

def choose(parent,active,event,first,original_zone):
 body(parent);need(len(active)==2 and len(set(active))==2 and all(type(z) is int and 0<=z<4 for z in active) and len(event)==4,'actual current native top2/event panel');pool=[a for a in parent['ordered'] if a['selected']['zone'] in active and ((a['selected']['zone']!=original_zone) if first else event[a['selected']['zone']])];pool.sort(key=lambda a:(not event[a['selected']['zone']],a['selected']['current_mass_units'],a['selected']['zone']));return pool[0] if pool else None

def original(parent,z):
 body(parent);return next((a for a in parent['ordered'] if a['selected']['zone']==z),None)
