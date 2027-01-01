"""Presealed all exact nominal proposals; current observed shadow filter only."""
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y485.online import digest

def seal(panel,cur):
 body(panel);need(panel['tick']==cur['clock'][0]+1 and cur['clock']==[panel['tick']-1]*2 and panel['requested_coordinates']==4,'one prior whole original facet, current exact source scope');common=dict(panel_sha=panel['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=panel['tick'],physical_authority=False,actual_commit_required=True)
 cs=panel['candidates'] if panel['status']=='complete_nominal_proposal_panel' else [];need(len({a['zone'] for a in cs})==len(cs) and all(a['physical_authority'] is False for a in cs),'complete exact prior nominal distinct zone offers only');return stamp(dict(common,status=panel['status'],ordered=[stamp(dict(common,selected=a)) for a in cs]))

def choose(parent,active,event,first):
 body(parent);need(len(active)==2 and len(set(active))==2 and all(type(z) is int and 0<=z<4 for z in active) and len(event)==4,'actual current native top2/event panel');pool=[a for a in parent['ordered'] if a['selected']['zone'] in active and ((a['selected']['zone']!=0) if first else event[a['selected']['zone']])];pool.sort(key=lambda a:(not event[a['selected']['zone']],a['selected']['current_mass_units'],a['selected']['zone']));return pool[0] if pool else None

def original(parent):
 body(parent);return next((a for a in parent['ordered'] if a['selected']['zone']==0),None)
