"""One actual source/M with feature-local collision containment, exact
selected scope access, independent role/factor proposals and typed receipt
router. Detached integration; ordinary Tape/runtime is not replaced.
"""
import json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,decode,keys,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from experiments.knowledge_core_unification.purple_hkb_unified_carrier_jan01.bridge import issue_read
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.delta import update as feature_delta,resume_geometry as feature_resume
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess,update_scopes,resume_geometry as scope_resume
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import issue as feature_issue
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scope_router import read_batch
from experiments.knowledge_core_unification.purple_shared_law_jan01.exchange import binding
from public29 import FactorPublic,FactorCue
from role34 import RolePublic
from deep30 import PathCue
from envelope import normalized,source_cut,MAX_WIRE,ref
VERSION='purple.hkb.feature-context-one-owner-envelope.v1'

class Coordinator:
    def __init__(self,body,view,local,scopes,factor):
        require(type(body)is PersistentCompactGate and type(view)is View and view.body is body and view.current()and type(local)is EnrolledLaw and local.feature==8 and local.view is view and local.current(),'actual one source local8 access')
        require(type(scopes)is tuple and 1<=len(scopes)<=4 and all(type(l)is EnrolledLaw and l.feature==17 and type(l.view)is ScopedAccess and l.view.parent is view and l.current()for l in scopes)and len({l.view.scope for l in scopes})==len(scopes),'exact actual enrolled scope access')
        require(type(factor)is FactorPublic and factor.body.gate is body and factor.a.state==body._state(),'actual same-source factor view');self.body=body;self.view=view;self.local=local;self.scopes=scopes;self.factor=factor;self.role=RolePublic(factor);self._scope_views=tuple(l.view for l in scopes);self._scope_names=tuple(v.scope for v in self._scope_views);self._mode=view.mode;self._derived_status="current";self._cut=body._state();self._seal()
    def _refs(self):return (self.body,self.view,self.local,self.scopes,self.factor,self.role,self._scope_views,self._scope_names,self._mode,self._derived_status,self._cut)
    def _seal(self):self._issued=self._refs()
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,self._refs(),strict=True))and self.local.view.body is self.body and all(l.view.body is self.body for l in self.scopes)and self.factor.body.gate is self.body and self.role.p is self.factor,'one actual source only')
        st=self.body._state();require(st==self._cut,'actual source changed outside coordinator')
        if self.view is None:require(self._derived_status=='derived_unavailable'and not self._scope_views and self.local.retired and all(l.retired for l in self.scopes),'unavailable optional view cannot be active')
        else:require(self.view.body is self.body and self.view.current()and all(v.parent is self.view and v.current()for v in self._scope_views),'derived current cell/scope view missing')
        return st
    def _recover_derived(self,reason):
        # The authoritative source CAS is already committed. Do not retry or
        # rollback it because optional proof views failed. A missed transition
        # cannot retain previous model authority; cold proof is read-only.
        u0=self.local.retire('derived transition unavailable; explicit requalification');us=tuple(l.retire('derived transition unavailable; explicit requalification')for l in self.scopes)
        try:
            v=View(self.body,mode=self._mode);vs=tuple(ScopedAccess(v,x)for x in self._scope_names);require(v.current()and all(x.current()for x in vs),'fresh derived source cut');self.view=v;self._scope_views=vs;self._derived_status='cold_rebuilt_retired'
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError,RuntimeError):
            self.view=None;self._scope_views=();self._derived_status='derived_unavailable'
        self._cut=self.body._state();self._seal()
        return u0,us,dict(status=self._derived_status,reason=type(reason).__name__),{}
    def write(self,ops):
        require(type(ops)is tuple and 1<=len(ops)<=64 and all(type(o)in(Write,Revoke)for o in ops),'typed actual observation or revoke');before=self.current_source();prior=self.view;n=len(self.body.owner._journal);change=self.body.write(ops);st=self.body._state();count=len(self.body.owner._journal)-n;require(st[0]-before[0]==count,'actual source journal and epoch')
        if count:
            try:
                require(prior is not None,'optional view was unavailable before committed source update');tr=self.body.transition;new,pm=feature_delta(prior,tr)
                nv,sm=update_scopes(self._scope_views,new,tr);u0=self.local.advance(new,tr);us=tuple(l.advance(v,tr)for l,v in zip(self.scopes,nv,strict=True));self.view=new;self._scope_views=nv;self._cut=st;self._seal()
            except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError,RuntimeError)as exc:u0,us,pm,sm=self._recover_derived(exc)
        else:pm=sm={};u0=dict(status='unchanged_source');us=tuple(dict(status='unchanged_source')for _ in self.scopes)
        q=self.role.sync_after_external();require(q['source_replayed']is False and len(self.body.owner._journal)==n+count and self.current_source()==st,'derived access replayed or mixed actual source');return dict(status=change.status,derived_status=self._derived_status,actual_receipt_mutations=count,feature_update=u0,scope_updates=us,feature_delta=pm,scope_delta=sm,role=q,execution_permitted=False,source_replayed=False)
    @classmethod
    def over(cls,body,view,local,scopes,factor):
        return cls(body,view,local,scopes,factor)
    def resume(self,*,budget):
        st=self.current_source();require(st[1]is None,'explicit pending geometry resume');n=len(self.body.owner._journal);change=self.body.resume(budget=budget);after=self.body._state();require(len(self.body.owner._journal)==n and after[0]==st[0]and after[2]==st[2],'geometry resume cannot mutate source')
        if after[1]is not None:
            try:
                require(self.view is not None,'optional pending view unavailable');new=feature_resume(self.view);nv=tuple(scope_resume(v,new)for v in self._scope_views);u0=self.local.resume_geometry(new);us=tuple(l.resume_geometry(v)for l,v in zip(self.scopes,nv,strict=True));self.view=new;self._scope_views=nv;self._cut=after;self._seal()
            except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError,RuntimeError)as exc:u0,us,_,_=self._recover_derived(exc)
        else:u0=dict(status='pending_memory');us=tuple(dict(status='pending_memory')for _ in self.scopes);self._cut=after;self._seal()
        q=self.role.sync_after_external();require(q['source_replayed']is False and len(self.body.owner._journal)==n and self.current_source()==after,'derived pending resume never replays source');return dict(status=change.status,derived_status=self._derived_status,feature_update=u0,scope_updates=us,role=q,source_replayed=False,execution_permitted=False)
    def confirm_scope(self,i,guard):
        self.current_source();require(self.view is not None and type(i)is int and 0<=i<len(self.scopes),'explicit scope requalification');z=self.scopes[i].confirm(self._scope_views[i],guard);self.scopes=self.scopes[:i]+(z,)+self.scopes[i+1:];self._seal();return z.digest
    def confirm_local(self,guard):
        self.current_source();require(self.view is not None,'actual current feature view');self.local=self.local.confirm(self.view,guard);self._seal();return self.local.digest
    def exchange(self,reads,factors,local,paths,inputs):
        require(type(reads)is tuple and len(reads)<=16 and all(type(x)is bytes for x in reads)and type(factors)is tuple and len(factors)<=16 and all(type(x)is FactorCue for x in factors)and type(local)is tuple and all(f==8 for _,f in local)and type(paths)is tuple and len(paths)<=8 and all(type(x)is PathCue for x in paths)and type(inputs)is tuple and len(inputs)<=64,'bounded typed source and separate lanes');st=self.current_source()
        laws=(self.local,*self.scopes);active=tuple(l.current()for l in laws)
        a=[json.loads(issue_read(self.body,p))for p in reads];b=[json.loads(self.factor.propose_factor(q).wire())for q in factors];c=json.loads(feature_issue(self.view,self.local,local))if local and self.view is not None else None;d=[json.loads(self.role.solve(q))for q in paths];e=json.loads(read_batch(self.view,self.scopes,inputs,17))if inputs and self.view is not None else dict(type='purple.actual-scope-receipt-router-batch.v1',binding=binding(self.body),rows=[],unique_scope_routes={},status='derived_unavailable'if self.view is None else'no_requests',source_authority=False,execution_permitted=False)
        require(self.current_source()==st and all(not x or l.current()for x,l in zip(active,laws,strict=True)),'different source cuts or independent guard across complete feature/context views')
        return encode(dict(version='purple.one-owner-feature-context.v1',source_state=st,source_epoch=st[0],source_reads=a,factor_resonances=b,domain_hypotheses=None,role_path_resonances=d,feature_local=c,scope_router=e,derived_status=self._derived_status,source_authority=False,execution_permitted=False))

def same_cut(binding,st,owner):return binding['owner']==owner and [binding['epoch'],binding['generation'],binding['source_directory']]==st

def normalized_feature(body,owner):
    z=normalized(body,owner);st=source_cut(body);p=body['feature_local']
    if p is not None:
        require(same_cut(p['binding'],st,owner)and p['source_authority']is False and p['execution_permitted']is False,'local feature actual source cut')
        for i,x in enumerate(p['results']):
            at=('feature_local','results',i);r=x['result'];s=r['status'];v=x['blue'];require(v['source_authority']is False and v['execution_permitted']is False and(r['feature']==8),'local access source authority');require((s=='hypothesis')==(x['model']is not None),'local access proof')
            if s=='hypothesis':require(v['ordinal']is None and v['confidence']is None,'no implied observed feature')
            z['blue'].append(ref(at+('blue',),'hypothetical_geometry'if s=='hypothesis'else'observed_geometry'if s=='observed_fact'else'unavailable_geometry',origin='feature_local_collision_access',status=s,ordinal_from_actual_source=s=='observed_fact'))
            z['yellow'].append(ref(at+('yellow',),'feature_local_reference',status=s,answer=None,token_id=None,logit=None,physical_state=None));z['uncertainty'].append(ref(at,'feature_local_status',status=s,probability=None))
    q=body['scope_router'];require(same_cut(q['binding'],st,owner)and q['source_authority']is False and q['execution_permitted']is False,'scope router actual source cut')
    if body.get('derived_status')=='derived_unavailable':
        require(p is None and not q['rows'] and q.get('status')=='derived_unavailable','unavailable optional proof cannot claim access');z['uncertainty'].append(ref(('derived_status',),'optional_derived_view_unavailable',status='derived_unavailable',probability=None))
    for i,x in enumerate(q['rows']):
        at=('scope_router','rows',i);s=x['route_status'];cs=x['candidates'];chosen=x['chosen'];require(x['source_authority']is False and x['execution_permitted']is False and x['uncertainty']['probability']is None,'actual scope proposal authority');require(chosen is None or(type(chosen)is dict and s=='unique_actual_source_route'and len(cs)==1 and chosen==cs[0] and chosen['status'] in ('observed_fact','hypothesis') and chosen['evidence']is not None),'ambiguous or unavailable route cannot give chosen output')
        for j,c in enumerate(cs):
            v=c['evidence'];p=at+('candidates',j);status=c['status'];kind='unavailable_geometry'
            if v is not None:
                require(v['result']['status']==status and v['blue']['source_authority']is False and v['blue']['execution_permitted']is False,'scope candidate evidence')
                if status=='hypothesis':require(v['blue']['ordinal']is None and v['blue']['confidence']is None,'scope hypothesis not observation');kind='competing_hypothetical_geometry'if len(cs)>1 else'hypothetical_geometry'
                elif status=='observed_fact':kind='observed_geometry'
            z['blue'].append(ref(p,kind,origin='actual_receipt_scope_candidate',status=status,scope=c['route']['scope'],ordinal_from_actual_source=status=='observed_fact'))
            z['yellow'].append(ref(p,'actual_receipt_scope_reference',status=status,scope=c['route']['scope'],answer=None,token_id=None,logit=None,physical_state=None))
        z['uncertainty'].append(ref(at,'actual_receipt_route_status',status=s,candidate_count=len(cs),probability=None))
    return z

def issue(owner,reads,factors,local,paths,inputs):
    require(type(owner)is Coordinator,'explicit detached actual feature-context coordinator');st=owner.current_source();laws=(owner.local,*owner.scopes);active=tuple(l.current()for l in laws);raw=owner.exchange(reads,factors,local,paths,inputs);body=decode(raw,MAX_WIRE);name=owner.body.owner._owner.namespace;lanes=normalized_feature(body,name);wire=encode(dict(version=VERSION,binding_owner=name,binding_source_cut=st,evidence_sha256=sha256(raw).hexdigest(),body=body,lanes=lanes,source_authority=False,execution_permitted=False));require(len(wire)<=MAX_WIRE and owner.current_source()==st and all(not a or l.current()for a,l in zip(active,laws,strict=True)),'bounded exact current cross-colour proof');return wire

def receive(raw,owner,reads,factors,local,paths,inputs):
    try:
        require(type(owner)is Coordinator and type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'exact detached actual owner and proof');x=decode(raw,MAX_WIRE);keys(x,'version binding_owner binding_source_cut evidence_sha256 body lanes source_authority execution_permitted')
        if x['binding_owner']!=owner.body.owner._owner.namespace:return dict(status='foreign_owner')
        if x['binding_source_cut']!=list(owner.current_source()):return dict(status='stale_or_wrong_cut')
        if x['version']!=VERSION or x['source_authority']is not False or x['execution_permitted']is not False:return dict(status='invalid')
        if sha256(encode(x['body'])).hexdigest()!=x['evidence_sha256'] or encode(x['lanes'])!=encode(normalized_feature(x['body'],x['binding_owner'])):return dict(status='invalid')
        if raw!=issue(owner,reads,factors,local,paths,inputs):return dict(status='not_current_exact_evidence')
        return dict(status='verified_separate_evidence_only')
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError):return dict(status='invalid_or_unavailable')
