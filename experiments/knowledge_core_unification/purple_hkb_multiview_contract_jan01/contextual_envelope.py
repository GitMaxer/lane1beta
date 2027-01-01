"""One authoritative source, independent local domains, typed role paths,
multiple contextual hypotheses. No averaging or Yellow action permission.
"""
import json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,decode,keys,require
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import pin
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.overlap_registry import OverlapRegistry
from role_coordinator import RolePathCoordinator
from envelope import normalized,source_cut,MAX_WIRE,namespace,ref
VERSION='purple.hkb.contextual-one-owner-envelope.v1'

class Contextual:
    def __init__(self,body,registry):
        require(type(body)is RolePathCoordinator and type(registry)is OverlapRegistry and registry.observer is body.core.domains.actual,'one actual shared observer')
        require(all(l.current()for l in registry.laws),'initial separately qualified regions');self.body=body;self.root=body.core;self.observer=body.core.domains.actual;self.registry=registry;self._issued=(self.body,self.root,self.observer,self.registry)
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,(self.body,self.root,self.observer,self.registry),strict=True))and self.root.domains.actual is self.observer and self.registry.observer is self.observer and self.observer.body is self.root.body,'split contextual source authority');return self.body.current_source()
    def write(self,ops):
        self.current_source();g=self.root.body;prior=g.owner._atlas._state;old=pin(self.observer);z=self.body.write(ops);n=len(g.owner._journal)
        q=self.registry.follow_external(prior,g.transition)if old!=pin(self.observer)else dict(status='unchanged_source',source_replayed=False)
        require(len(g.owner._journal)==n and q['source_replayed']is False,'derived context replayed source');return z|dict(context_regions=q)
    def exchange(self,reads,factors,local,paths,queries):
        st=self.current_source();core=json.loads(self.body.exchange(reads,factors,local,paths));q=json.loads(self.registry.exchange(queries));b=q['binding']
        require([b['epoch'],b['generation'],b['source_directory']]==list(st)and self.current_source()==st,'different source cuts across context and core lanes');return encode(core|dict(version='purple.one-owner-multi-view-context-regions.v1',context_regions=q))

def lanes(body,owner):
    z=normalized(body,owner);q=body['context_regions'];b=q['binding'];st=source_cut(body);require([b['epoch'],b['generation'],b['source_directory']]==st and b['owner']==owner and q['source_authority']is False and q['execution_permitted']is False,'actual same owner context source cut')
    for i,x in enumerate(q['results']):
        p=('context_regions','results',i);s=x['status'];chosen=x['chosen'];cs=x['candidates'];require(x['source_authority']is False and x['execution_permitted']is False and x['uncertainty']['probability']is None,'context authority boundary')
        if s in ('observed_fact','hypothesis'):
            require(chosen is not None and chosen['result']['status']==s,'explicit chosen contextual fact or hypothesis');v=chosen['blue'];require(v['source_authority'] is False and v['execution_permitted'] is False,'no context execution')
            if s=='observed_fact':require(not cs and chosen['model'] is None,'observed target must precede proposals')
            else:require(len(cs)==1 and tuple(x['matched_regions'])==(cs[0]['region'],)and cs[0]['evidence']==chosen and chosen['model'] is not None and v['ordinal']is None and v['confidence']is None,'one bounded context hypothesis only')
            z['blue'].append(ref(p+('chosen','blue'),'observed_geometry'if s=='observed_fact'else'hypothetical_geometry',origin='context_region',status=s,feature=chosen['result']['feature'],ordinal_from_actual_source=s=='observed_fact'))
            z['yellow'].append(ref(p+('chosen','yellow'),'context_region_reference',status=s,answer=None,token_id=None,logit=None,physical_state=None))
        elif s in ('ambiguous_regions','ambiguous_regions_with_unqualified_candidate'):
            require(chosen is None and len(cs)==len(x['matched_regions'])>=2 and tuple(c['region']for c in cs)==tuple(x['matched_regions'])and len({c['region']for c in cs})==len(cs),'ambiguous contexts must remain distinct')
            for k,c in enumerate(cs):
                e=c['evidence'];v=e['blue'];require(e['result']['status']==c['status'] and v['source_authority']is False and v['execution_permitted']is False,'candidate status/source boundary')
                if c['status']=='hypothesis':require(v['ordinal']is None and v['confidence']is None,'hypothesis not observed')
                z['blue'].append(ref(p+('candidates',k,'evidence','blue'),'competing_hypothetical_geometry'if c['status']=='hypothesis'else'unavailable_geometry',origin='separate_context_candidate',status=c['status'],region=c['region'],ordinal_from_actual_source=False))
                z['yellow'].append(ref(p+('candidates',k,'evidence','yellow'),'competing_context_reference',status=c['status'],region=c['region'],answer=None,token_id=None,logit=None,physical_state=None))
        else:require(chosen is None and all(c['status']!='hypothesis'for c in cs),'refusal cannot carry a chosen hypothesis')
        z['uncertainty'].append(ref(p,'context_region_uncertainty',status=s,matched_regions=x['matched_regions'],candidate_statuses=tuple(c['status']for c in cs),probability=None))
    return z

def issue(owner,reads,factors,local,paths,queries):
    require(type(owner)is Contextual,'explicit actual contextual observer');st=owner.current_source();raw=owner.exchange(reads,factors,local,paths,queries);body=decode(raw,MAX_WIRE);name=namespace(owner.body);z=lanes(body,name);wire=encode(dict(version=VERSION,binding_owner=name,binding_source_cut=st,evidence_sha256=sha256(raw).hexdigest(),body=body,lanes=z,source_authority=False,execution_permitted=False));require(len(wire)<=MAX_WIRE and owner.current_source()==st,'bounded exact current context proof');return wire

def receive(raw,owner,reads,factors,local,paths,queries):
    try:
        require(type(owner)is Contextual and type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'explicit contextual proof');x=decode(raw,MAX_WIRE);keys(x,'version binding_owner binding_source_cut evidence_sha256 body lanes source_authority execution_permitted')
        if x['binding_owner']!=namespace(owner.body):return dict(status='foreign_owner')
        if x['binding_source_cut']!=list(owner.current_source()):return dict(status='stale_or_wrong_cut')
        if x['version']!=VERSION or x['source_authority']is not False or x['execution_permitted']is not False:return dict(status='invalid')
        if sha256(encode(x['body'])).hexdigest()!=x['evidence_sha256'] or encode(x['lanes'])!=encode(lanes(x['body'],x['binding_owner'])):return dict(status='invalid')
        if raw!=issue(owner,reads,factors,local,paths,queries):return dict(status='not_current_exact_evidence')
        return dict(status='verified_separate_evidence_only')
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError):return dict(status='invalid_or_unavailable')
