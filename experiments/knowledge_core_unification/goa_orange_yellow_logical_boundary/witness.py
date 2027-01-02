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
    def __init__(self,body,world,pairs):
        self.body=body;self.world=world
        if type(pairs)is not tuple or not 1<=len(pairs)<=256 or any(type(p)is not tuple or len(p)!=2 for p in pairs):raise ValueError('bounded explicit caller enumeration required')
        for a,s in pairs:_bounded_name(a);_bounded_name(s)
        if len(set(a for a,s in pairs))!=len(pairs)or len(set(s for a,s in pairs))!=len(pairs):raise ValueError('explicit unique caller enumeration required')
        self.pairs=pairs
    def evaluate(self,body,world,req,api,binding,task,nav,*,budget=100000):
        if body is not self.body or world is not self.world:return BoundaryResult('foreign_or_new_owner_snapshot')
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
        y=api.read_logical_alternatives(binding,world,task,nav,budget=budget,policy='sequential')
        assert not(y.identity_verified or y.execution_permitted or y.write_permitted)
        selected=tuple(a.subject for a in y.alternatives)
        args=dict(orange_status=r.status,orange_calls=r.hkb_calls,orange_unread=unread,orange_scope_complete=True,yellow_status=y.status,yellow_work=y.work,yellow_complete=y.selected_batch_complete,yellow_qualified=y.every_candidate_qualified,yellow_subjects=selected)
        if not y.selected_batch_complete or not y.every_candidate_qualified:return BoundaryResult('yellow_scope_unqualified',**args)
        if set(selected)!=subjects or len(selected)!=len(subjects):return BoundaryResult('explicit_selected_inventory_mismatch',**args)
        if y.status!='invariant_conditional_over_selected':return BoundaryResult('yellow_no_conditional_agreement',**args)
        return BoundaryResult('detached_conditional_agreement',conditional_values=y.invariant_conditional_values,**args)

def yellow_fixture(h,m,kind):
    api=m['logical_alternatives'];ex=m['extraction'];lc=m['law_catalog'];binding=m['hkb_direct'].bind_hkb_read(h.read)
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
        w,b,t,n=yellow_fixture(h,m,'same');s=DetachedScopeSession(body,w,pairs)
        a=s.evaluate(body,w,fixed,api,b,t,n);assert a.status=='detached_conditional_agreement'and a.conditional_values==('x',);results['full_same']=asdict(a)
        r=s.evaluate(body,w,lazy,api,b,t,n);assert r.status=='orange_current_scope_incomplete'and not r.conditional_values and r.yellow_status is None;results['lazy_same_blocked']=asdict(r)
        # Yellow independent positive still legitimate, never an association
        # between separate evidence systems.
        control=api.read_logical_alternatives(b,w,t,n,budget=100000,policy='sequential');assert control.status=='invariant_conditional_over_selected'
        results['independent_yellow_same']=dict(status=control.status,values=control.invariant_conditional_values,execution_permitted=control.execution_permitted)
        for kind in ('distinct','conflict','unknown'):
            w2,b2,t2,n2=yellow_fixture(h,m,kind);ss=DetachedScopeSession(body,w2,pairs)
            out=ss.evaluate(body,w2,fixed,api,b2,t2,n2);assert out.status=='yellow_no_conditional_agreement'and not out.conditional_values
            results['full_'+kind]=asdict(out)
        stale=s.evaluate(body,w,fixed,api,b,t,replace(n,generation='foreign'));assert stale.status=='yellow_scope_unqualified'
        results['stale_yellow']=asdict(stale)
        incomplete=s.evaluate(body,w,fixed,api,b,replace(t,navigation=replace(t.navigation,max_seeds=1)),n);assert incomplete.status=='yellow_scope_unqualified'and not incomplete.conditional_values
        results['incomplete_yellow']=asdict(incomplete)
        # Omitted caller alternative can still be a complete Yellow singleton
        # in its *own* scope; this does not equal the paired explicit inventory.
        short=s.evaluate(body,w,fixed,api,b,t,replace(n,candidates=n.candidates[:1]));assert short.status=='explicit_selected_inventory_mismatch'
        results['omitted_alternative']=asdict(short)
        wrong=DetachedScopeSession(body,w,((pairs[0][0],'a'),(pairs[1][0],'other')))
        out=wrong.evaluate(body,w,fixed,api,b,t,n);assert out.status=='explicit_selected_inventory_mismatch'
        results['explicit_mapping_mismatch']=asdict(out)
        # Complete current source scope can have ambiguous geometry; the
        # independent Yellow conditional agreement does not require top-one.
        qb,qz=world_partial_query(seed,n=2);qpairs=tuple((x.anchor,k)for x,k in zip(qz[0].candidates,('a','b'),strict=True))
        qs=DetachedScopeSession(qb,w,qpairs);qa=qs.evaluate(qb,w,RoleBatchRequest(qz,9,'fixed'),api,b,t,n)
        assert qa.status=='detached_conditional_agreement'and qa.orange_status=='ambiguous_geometry'
        results['full_ambiguous_geometry_same']=asdict(qa)
        wclone=h.Map.load(w.dump());assert wclone is not w and wclone.version==w.version
        results['map_clone']=asdict(s.evaluate(body,wclone,fixed,api,b,t,n))
        # Same-content ABA in Yellow immutable map must not reuse owner.
        row=next(iter(w.records.values()));changed=w.revise(retract=(row.key,),add=(replace(row,source='other'),));aba=changed.revise(retract=(row.key,),add=(row,))
        assert aba.version==w.version and aba is not w
        results['map_aba']=asdict(s.evaluate(body,aba,fixed,api,b,t,n))
        bodyclone=type(body).loads(body.dumps())
        results['orange_clone']=asdict(s.evaluate(bodyclone,w,fixed,api,b,t,n))
        assert all(results[k]['status']=='foreign_or_new_owner_snapshot'for k in ('map_clone','map_aba','orange_clone'))
        assert body.dumps()==before
        geometric=refine_roles(body,namespace=ns,blocks=z,budget=9,engine='prepared')
        loser=next(x for x in geometric.rows if x.unread)
        j=next(j for j,k in enumerate(z)if k.spec.key==loser.unread[0]);i=next(i for i,x in enumerate(z[j].candidates)if x.anchor==loser.anchor)
        f=body.read(z[j].candidates[i].packet);body.revoke(f.pins[0]);after=refine_roles(body,namespace=ns,blocks=z,budget=9,engine='prepared')
        assert geometric==after
        results['unread_loser_revoke_lazy']=asdict(s.evaluate(body,w,lazy,api,b,t,n))
        after_full=s.evaluate(body,w,fixed,api,b,t,n);assert after_full.status=='orange_current_scope_incomplete'and after_full.orange_status=='partial_scope'
        results['unread_loser_revoke_full']=asdict(after_full)
        assert not any(v.get('execution_permitted',False)or v.get('production_association_permitted',False)for v in results.values())
        rows.append(dict(seed=seed,geometric_winner_unchanged_after_revoke=True,cases=results))
    return dict(yellow_head=PINS['yellow_head'],hkb_ultimate_head=PINS['hkb_ultimate_head'],rows=rows,source_identity_verified=False,production_association_permitted=False,native_ticks=0)

if __name__=='__main__':
    h,m,used=load_pinned(os.environ['G59_HKB_CORE'],os.environ['G59_YELLOW_SOURCE'])
    r=run(h,m);r['actual_imported_module_pins']=used;print(json.dumps(r,indent=2))
