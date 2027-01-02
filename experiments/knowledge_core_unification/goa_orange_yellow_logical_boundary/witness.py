"""G59 detached current geometry scope and independently verified Yellow alternatives."""
from dataclasses import dataclass,field,asdict,replace
from pathlib import Path
from hashlib import sha256
import importlib,types,sys,json,os
from ..goa_orange_integration.role_refinement import refine_roles
from ..goa_orange_integration.role_refinement_batch import RoleBatchRequest
from ..goa_orange_integration.test_role_refinement import world as orange_fixture
from ..goa_orange_integration.test_shared_query_star import world_partial_query
from ..goa_orange_integration.observed_facet_bounds import _bounded_name

PINS=json.loads((Path(__file__).parent/'SOURCE_PINS.json').read_text())

_ISSUER=object()

@dataclass(frozen=True,init=False)
class _PinnedYellowVerifier:
    _issuer:object
    module:object
    read:object
    read_code:object
    result_type:type
    task_type:type
    navigation_type:type
    binding_type:type
    map_type:type
    hkb_module:object
    hkb_read:object
    binding:object
    binding_current:object
    binding_current_code:object
    def __init__(self,issuer,h,m):
        if issuer is not _ISSUER:raise ValueError('verified pinned module capability required')
        api=m['logical_alternatives'];direct=m['hkb_direct']
        # Bind the actual loaded upstream read once using Yellow's own
        # executable/source verification, never accept a caller-assembled
        # HKBReadBinding dataclass as that capability.
        binding=direct.bind_hkb_read(h.read)
        fields=dict(_issuer=issuer,module=api,read=api.read_logical_alternatives,read_code=api.read_logical_alternatives.__code__,
                    result_type=api.LogicalAlternatives,task_type=api.LogicalAlternativeTask,navigation_type=m['extraction'].NavigationBatch,
                    binding_type=direct.HKBReadBinding,map_type=h.Map,hkb_module=h,hkb_read=h.read,binding=binding,
                    binding_current=direct._binding_current,binding_current_code=direct._binding_current.__code__)
        for k,v in fields.items():object.__setattr__(self,k,v)
    def current(self):
        # Source bytes verified at loader; reject replacing the actual
        # imported function/module, or presenting a caller-constructed
        # binding. This is a research contract, not a Python sandbox.
        return (self._issuer is _ISSUER and sys.modules.get(self.module.__name__)is self.module
                and self.module.read_logical_alternatives is self.read and self.read.__code__ is self.read_code
                and self.module.LogicalAlternatives is self.result_type and self.module.LogicalAlternativeTask is self.task_type
                and self.hkb_module.read is self.hkb_read and self.binding.read_fn is self.hkb_read
                and self.binding.map_type is self.map_type and self.binding.source_sha256==PINS['hkb_core_sha256']
                and self.binding_current.__code__ is self.binding_current_code and self.binding_current(self.binding))

def load_pinned(hkb_path,yellow_folder):
    hp=Path(hkb_path);folder=Path(yellow_folder).resolve()
    if sha256(hp.read_bytes()).hexdigest()!=PINS['hkb_core_sha256']:raise ValueError('pinned HKB core changed')
    files={p.name:sha256(p.read_bytes()).hexdigest()for p in folder.glob('*.py')}
    if files!=PINS['yellow_files']:raise ValueError('pinned Yellow source inventory changed')
    pkg='goa_gy17_pinned_external'
    # Clear any earlier isolated instance, not any publisher modules.
    for k in tuple(sys.modules):
        if k==pkg or k.startswith(pkg+'.'):del sys.modules[k]
    package=types.ModuleType(pkg);package.__path__=[str(folder)];sys.modules[pkg]=package
    names=('logical_alternatives','extraction','hkb_direct','law_catalog','benchmark_proofs_hkb')
    m={k:importlib.import_module(pkg+'.'+k)for k in names}
    h=m['benchmark_proofs_hkb'].load_core(hp)
    used={}
    for k,v in tuple(sys.modules.items()):
        if k.startswith(pkg+'.'):
            p=Path(v.__file__).resolve()
            if p.parent!=folder or p.name not in PINS['yellow_files'] or sha256(p.read_bytes()).hexdigest()!=PINS['yellow_files'][p.name]:
                raise ValueError('Yellow imported different source file')
            used[p.name]=PINS['yellow_files'][p.name]
    m['_verifier']=_PinnedYellowVerifier(_ISSUER,h,m)
    return h,m,used

@dataclass(frozen=True)
class BoundaryResult:
    status:str
    orange_status:str|None=None
    orange_calls:int=0
    orange_unread:int=0
    orange_scope_complete:bool=False
    yellow_status:str|None=None
    yellow_work:int=0
    yellow_complete:bool=False
    yellow_qualified:bool=False
    yellow_subjects:tuple=()
    conditional_values:tuple=()
    source_identity_verified:bool=field(default=False,init=False)
    production_association_permitted:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

class DetachedScopeSession:
    """Fixture diagnostic, explicit inventory pairing only; no source join."""
    def __init__(self,body,world,pairs,verifier,binding):
        if type(verifier)is not _PinnedYellowVerifier or not verifier.current()or type(binding)is not verifier.binding_type or binding is not verifier.binding or type(world)is not verifier.map_type:raise ValueError('exact pinned Yellow verifier/binding/Map required')
        self.body=body;self.world=world;self._verifier=verifier;self._binding=binding
        if type(pairs)is not tuple or not 1<=len(pairs)<=256 or any(type(p)is not tuple or len(p)!=2 for p in pairs):raise ValueError('bounded explicit caller enumeration required')
        for a,s in pairs:_bounded_name(a);_bounded_name(s)
        if len(set(a for a,s in pairs))!=len(pairs)or len(set(s for a,s in pairs))!=len(pairs):raise ValueError('explicit unique caller enumeration required')
        self.pairs=pairs
    def evaluate(self,body,world,req,task,nav,*,budget=100000):
        if body is not self.body or world is not self.world:return BoundaryResult('foreign_or_new_owner_snapshot')
        verifier=self._verifier
        if type(verifier)is not _PinnedYellowVerifier or not verifier.current()or type(self._binding)is not verifier.binding_type or self._binding is not verifier.binding or type(task)is not verifier.task_type or type(nav)is not verifier.navigation_type:return BoundaryResult('yellow_verifier_contract_failure')
        if type(req)is not RoleBatchRequest or type(req.blocks)is not tuple or not req.blocks:raise ValueError('explicit current role request')
        expected={a for a,_ in self.pairs};subjects={s for _,s in self.pairs}
        if {r.anchor for r in req.blocks[0].candidates}!=expected:return BoundaryResult('explicit_orange_inventory_mismatch')
        r=refine_roles(body,namespace=body._owner.namespace,blocks=req.blocks,budget=req.budget,policy=req.policy,engine=req.engine,shared_query=req.shared_query,star_byte_cap=req.star_byte_cap,star_comparison_cap=req.star_comparison_cap,star_engine=req.star_engine,star_ceiling=req.star_ceiling)
        unread=sum(len(x.unread)for x in r.rows)
        B=len(req.blocks)
        complete=(r.hkb_calls==r.total_inventory_packets and not r.refusals and len(r.query_evidence)==B and {x.anchor for x in r.rows}==expected and all(not x.unread and len(x.evidence)==B and all(e.status=='observed'for e in x.evidence)for x in r.rows))
        if not complete:return BoundaryResult('orange_current_scope_incomplete',r.status,r.hkb_calls,unread)
        # Separate exact Yellow replay; never pass geometry score, source
        # digest, inferred identity, partial scope, or previous Yellow proof.
        y=verifier.read(self._binding,world,task,nav,budget=budget,policy='sequential')
        if type(y)is not verifier.result_type or not verifier.current()or y.identity_verified or y.execution_permitted or y.write_permitted:
            return BoundaryResult('yellow_verifier_contract_failure',orange_status=r.status,orange_calls=r.hkb_calls,orange_unread=unread,orange_scope_complete=True)
        selected=tuple(a.subject for a in y.alternatives)
        args=dict(orange_status=r.status,orange_calls=r.hkb_calls,orange_unread=unread,orange_scope_complete=True,yellow_status=y.status,yellow_work=y.work,yellow_complete=y.selected_batch_complete,yellow_qualified=y.every_candidate_qualified,yellow_subjects=selected)
        if not y.selected_batch_complete or not y.every_candidate_qualified:return BoundaryResult('yellow_scope_unqualified',**args)
        if set(selected)!=subjects or len(selected)!=len(subjects):return BoundaryResult('explicit_selected_inventory_mismatch',**args)
        if y.status!='invariant_conditional_over_selected':return BoundaryResult('yellow_no_conditional_agreement',**args)
        return BoundaryResult('detached_conditional_agreement',conditional_values=y.invariant_conditional_values,**args)

def yellow_fixture(h,m,kind):
    api=m['logical_alternatives'];ex=m['extraction'];lc=m['law_catalog'];binding=m['_verifier'].binding
    roles=(h.Role('head','T','T',kind=='conflict'),)
    rows=[('a','head','x','source1'),('b','head','x' if kind=='same'else 'y','source2')]
    if kind=='conflict':rows.append(('a','head','y','source3'))
    if kind=='unknown':rows=rows[:1]
    w=h.Map({x:'T'for x in ('a','b','x','y')},roles,tuple(h.Fact(f'f{i}','C',a,p,b,s)for i,(a,p,b,s)in enumerate(rows)))
    pin,_=lc.caller_catalog_pin(binding,w,(),owner='owner',context='C');cue=(1.,)+(0.,)*63
    req=ex.GraphRequest('owner',w.version,'C',('head',),cue=cue,active_zones=(0,),min_score=.9,expected_scope_version=w.scope_versions['C'])
    nav=ex.NavigationBatch('owner',w.version,'C',(ex.NavigationSeed('a',0,cue),ex.NavigationSeed('b',0,(1.,1e-8)+(0.,)*62)))
    task=api.LogicalAlternativeTask(api.NavigationIntent(req),pin,())
    return w,binding,task,nav

def run(h,m):
    api=m['logical_alternatives'];rows=[]
    for seed in (23101,23107,23111):
        body,z=orange_fixture(seed,n=2,mode='easy');ns=body._owner.namespace
        fixed=RoleBatchRequest(z,9,'fixed');lazy=RoleBatchRequest(z,9,'best_first')
        pairs=tuple((x.anchor,s)for x,s in zip(z[0].candidates,('a','b'),strict=True))
        before=body.dumps();results={}
        w,b,t,n=yellow_fixture(h,m,'same');s=DetachedScopeSession(body,w,pairs,m['_verifier'],b)
        a=s.evaluate(body,w,fixed,t,n);assert a.status=='detached_conditional_agreement'and a.conditional_values==('x',);results['full_same']=asdict(a)
        r=s.evaluate(body,w,lazy,t,n);assert r.status=='orange_current_scope_incomplete'and not r.conditional_values and r.yellow_status is None;results['lazy_same_blocked']=asdict(r)
        # Yellow independent positive still legitimate, never an association
        # between separate evidence systems.
        control=api.read_logical_alternatives(b,w,t,n,budget=100000,policy='sequential');assert control.status=='invariant_conditional_over_selected'
        results['independent_yellow_same']=dict(status=control.status,values=control.invariant_conditional_values,execution_permitted=control.execution_permitted)
        for kind in ('distinct','conflict','unknown'):
            w2,b2,t2,n2=yellow_fixture(h,m,kind);ss=DetachedScopeSession(body,w2,pairs,m['_verifier'],b2)
            out=ss.evaluate(body,w2,fixed,t2,n2);assert out.status=='yellow_no_conditional_agreement'and not out.conditional_values
            results['full_'+kind]=asdict(out)
        stale=s.evaluate(body,w,fixed,t,replace(n,generation='foreign'));assert stale.status=='yellow_scope_unqualified'
        results['stale_yellow']=asdict(stale)
        incomplete=s.evaluate(body,w,fixed,replace(t,navigation=replace(t.navigation,max_seeds=1)),n);assert incomplete.status=='yellow_scope_unqualified'and not incomplete.conditional_values
        results['incomplete_yellow']=asdict(incomplete)
        # Omitted caller alternative can still be a complete Yellow singleton
        # in its *own* scope; this does not equal the paired explicit inventory.
        short=s.evaluate(body,w,fixed,t,replace(n,candidates=n.candidates[:1]));assert short.status=='explicit_selected_inventory_mismatch'
        results['omitted_alternative']=asdict(short)
        wrong=DetachedScopeSession(body,w,((pairs[0][0],'a'),(pairs[1][0],'other')),m['_verifier'],b)
        out=wrong.evaluate(body,w,fixed,t,n);assert out.status=='explicit_selected_inventory_mismatch'
        results['explicit_mapping_mismatch']=asdict(out)
        # Complete current source scope can have ambiguous geometry; the
        # independent Yellow conditional agreement does not require top-one.
        qb,qz=world_partial_query(seed,n=2);qpairs=tuple((x.anchor,k)for x,k in zip(qz[0].candidates,('a','b'),strict=True))
        qs=DetachedScopeSession(qb,w,qpairs,m['_verifier'],b);qa=qs.evaluate(qb,w,RoleBatchRequest(qz,9,'fixed'),t,n)
        assert qa.status=='detached_conditional_agreement'and qa.orange_status=='ambiguous_geometry'
        results['full_ambiguous_geometry_same']=asdict(qa)
        wclone=h.Map.load(w.dump());assert wclone is not w and wclone.version==w.version
        results['map_clone']=asdict(s.evaluate(body,wclone,fixed,t,n))
        # Same-content ABA in Yellow immutable map must not reuse owner.
        row=next(iter(w.records.values()));changed=w.revise(retract=(row.key,),add=(replace(row,source='other'),));aba=changed.revise(retract=(row.key,),add=(row,))
        assert aba.version==w.version and aba is not w
        results['map_aba']=asdict(s.evaluate(body,aba,fixed,t,n))
        bodyclone=type(body).loads(body.dumps())
        results['orange_clone']=asdict(s.evaluate(bodyclone,w,fixed,t,n))
        assert all(results[k]['status']=='foreign_or_new_owner_snapshot'for k in ('map_clone','map_aba','orange_clone'))
        assert body.dumps()==before
        geometric=refine_roles(body,namespace=ns,blocks=z,budget=9,engine='prepared')
        loser=next(x for x in geometric.rows if x.unread)
        j=next(j for j,k in enumerate(z)if k.spec.key==loser.unread[0]);i=next(i for i,x in enumerate(z[j].candidates)if x.anchor==loser.anchor)
        f=body.read(z[j].candidates[i].packet);body.revoke(f.pins[0]);after=refine_roles(body,namespace=ns,blocks=z,budget=9,engine='prepared')
        assert geometric==after
        results['unread_loser_revoke_lazy']=asdict(s.evaluate(body,w,lazy,t,n))
        after_full=s.evaluate(body,w,fixed,t,n);assert after_full.status=='orange_current_scope_incomplete'and after_full.orange_status=='partial_scope'
        results['unread_loser_revoke_full']=asdict(after_full)
        assert not any(v.get('execution_permitted',False)or v.get('production_association_permitted',False)for v in results.values())
        rows.append(dict(seed=seed,geometric_winner_unchanged_after_revoke=True,cases=results))
    return dict(yellow_head=PINS['yellow_head'],hkb_ultimate_head=PINS['hkb_ultimate_head'],rows=rows,source_identity_verified=False,production_association_permitted=False,native_ticks=0)

if __name__=='__main__':
    h,m,used=load_pinned(os.environ['G59_HKB_CORE'],os.environ['G59_YELLOW_SOURCE'])
    r=run(h,m);r['actual_imported_module_pins']=used;print(json.dumps(r,indent=2))
