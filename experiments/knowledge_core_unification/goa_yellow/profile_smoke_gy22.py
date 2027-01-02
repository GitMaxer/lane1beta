"""Isolated source profile smoke on actual externally pinned HKB; read only."""
from __future__ import annotations
import os,sys,json,subprocess,tempfile,hashlib,importlib,importlib.util,argparse
from pathlib import Path
from dataclasses import replace
try:
    from .profile_inventory_gy22 import PREFIX,PKG,HERE,git
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from profile_inventory_gy22 import PREFIX,PKG,HERE,git
    sys.path.pop(0)
CORE_SHA='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
CHESS_SHA='43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc'

def child(profile,root,inventory_path,reference):
    inv=json.loads(Path(inventory_path).read_text());p=inv['profiles'][profile]
    root=Path(root);ref=Path(reference);sys.path.insert(0,str(root))
    # No upstream HKB code copied into profile; load exact authorized core
    # directly from external file to avoid upstream experiments namespace.
    corepath=ref/'hkb/core.py';assert hashlib.sha256(corepath.read_bytes()).hexdigest()==CORE_SHA
    source_spec=importlib.util.spec_from_file_location('external_hkb_core_profile',corepath)
    h=importlib.util.module_from_spec(source_spec);sys.modules[source_spec.name]=h;source_spec.loader.exec_module(h)
    fixture=(ref/'examples/chess.json').read_bytes();assert hashlib.sha256(fixture).hexdigest()==CHESS_SHA
    bundle=json.loads(fixture);w=h.Map.load(bundle['map']);laws=tuple(h.Law.load(x) for x in bundle['laws'])
    before=w.version;owner='profile-smoke';cap=100000
    def load(name):return importlib.import_module(PKG+'.'+name)
    # Import all explicitly declared roots in canonical package from only
    # packaged modules; external historical scratch aliases unavailable.
    roots=[load(n) for n in p['roots']]
    hd=load('hkb_direct');binding=hd.bind_hkb_read(h.read)
    if profile!='structural_hypothesis':proofs=load('proofs');query=proofs.Query('конь',laws[0].head)
    receipts=[]
    def authority(r,work=None):
        assert getattr(r,'execution_permitted',False) is False
        assert getattr(r,'write_permitted',False) is False
        if work is not None:assert 0<=work<=cap
    def catalog(scope):
        lc=load('law_catalog');pin,_=lc.caller_catalog_pin(binding,w,laws,owner=owner,context=scope)
        c=lc.issue_law_catalog(binding,w,laws,pin,lc.CatalogBudget(max_work_units=cap));assert c.catalog is not None
        return pin,c.catalog
    if profile.startswith('fast_visible_observed') or profile=='fast_lawless_strict':
        fast=load('fast_menu')
        r=fast.dispatch(w,fast.RelationIntent(owner,w.version,'Б',query,laws,mode='hkb_visible'),budget=cap,hkb_binding=binding)
        authority(r,r.charged);assert r.status=='hkb_supported' and r.result.answer.values==('дерево',)
        pin,c=catalog('Б')
        for raw in (False,True):
            q=fast.FactOnlyQuery('конь',laws[0].head,'observed_fact_only')
            i=fast.ObservationIntent(pin,c,q,raw,laws if raw else None)
            x=fast.dispatch(w,i,budget=cap,hkb_binding=binding);authority(x,x.charged)
            assert x.status=='observed_slot_observed' and tuple(e.id for e in x.result.observations)==('B3',)
            receipts.append((f'observed_raw={raw}',x.status,x.charged))
        receipts.append(('visible',r.status,r.charged))
        assert PKG+'.cognitive_menu' not in sys.modules
        if profile=='fast_lawless_strict':
            for scope in ('Б','А'):
                r=fast.dispatch(w,fast.RelationIntent(owner,w.version,scope,query),budget=cap,hkb_binding=binding)
                authority(r,r.charged)
                if scope=='Б':assert r.status=='fact'
                else:assert r.status in ('unknown','unresolved') and r.result.stop=='no_declared_law'
                receipts.append(('lawless_strict_'+scope,r.status,r.charged))
            assert PKG+'.path_read' in sys.modules and PKG+'.adaptive_routing' not in sys.modules and PKG+'.pipeline_pooled' not in sys.modules
        else:
            # GY22 lawless path branch is intentionally omitted from the
            # narrower visible/observed-only closure, not silently fallback.
            try:fast.dispatch(w,fast.RelationIntent(owner,w.version,'Б',query),budget=cap,hkb_binding=binding)
            except ModuleNotFoundError as e:assert e.name==PKG+'.path_read';receipts.append(('outside_profile_lawless','not_packaged',0))
            else:raise AssertionError('unexpected lawless path in restricted profile')
        # Nonempty law strict_path always retains full fallback, which is
        # deliberately absent in both restricted fast profiles.
        try:fast.dispatch(w,fast.RelationIntent(owner,w.version,'Б',query,laws),budget=cap,hkb_binding=binding)
        except ModuleNotFoundError as e:assert e.name==PKG+'.cognitive_menu';receipts.append(('outside_profile_fallback','not_packaged',0))
        else:raise AssertionError('unexpected full menu in restricted profile')
    elif profile=='logical_conditional_core':
        pin,c=catalog('А');q=load('qualified_catalog_read').read_qualified_catalog(w,query,binding=binding,catalog=c,pin=pin,laws=laws,total_work_units=cap)
        authority(q,q.work_units);assert q.status=='conditional_derived' and {v.object for v in q.qualified_values}=={'медь'}
        lo=load('logical_orchestration');task=lo.LogicalTask(pin,laws,query)
        a=lo.orchestrate(binding,w,task,budget=cap);b=load('samecall_logical_reuse').orchestrate_reused(binding,w,task,budget=cap)
        for tag,r in (('orchestrate',a),('samecall',b)):
            authority(r,r.work);assert r.primary_qualified and r.status=='conditional_derived' and 'медь' in str(r.values)
            receipts.append((tag,r.status,r.work))
        receipts.append(('qualified_catalog',q.status,q.work_units))
        strict=load('path_read').read_path(w,owner=owner,context='Б',query=query,budget=cap)
        authority(strict,strict.work_units);assert strict.result.status=='fact'
        receipts.append(('strict_observation',strict.result.status,strict.work_units))
        headless=load('headless_audit_only').read_headless_nonfunctional_rule_audit(binding,w,query,owner=owner,generation=w.version,context='А',scope_version=w.scope_versions['А'],laws=laws,budget=cap,omit_intermediate_observation=True)
        authority(headless,headless.work_units);assert headless.status=='refused' and headless.reason=='nonfunctional_typed_head_required'
        receipts.append(('headless_original_functional','refused',headless.work_units))
    elif profile=='structural_hypothesis':
        # Exact upstream ScopeTests conflict revision expression (actual Map
        # API; no graph alteration or geometry reconstruction).
        actual=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')]);ex=load('extraction')
        req=ex.GraphRequest(owner,actual.version,'Б',tuple(r.name for r in actual.roles),subjects=('конь','пуговица'),expected_scope_version=actual.scope_versions['Б'])
        vb=ex.ExtractionBudget(max_work_units=cap,max_edges=64,max_nodes=64,max_seeds=16,max_roles=16,max_rows=64,max_lookups=128,max_role_checks=128)
        view=ex.extract_view(actual,req,vb,owner=owner);assert view.complete
        x=load('direct_relaxed_interval')
        r=x.qualified_direct_interval(actual,view,vb,owner=owner,total_budget=cap,k=3);assert r.ok and r.L<=3<=r.U and r.epistemic_kind=='hypothesis'
        receipts.append(('k3_interval',r.status,r.work))
        y=load('cardinality_topology').cardinality_compatibility_witness(actual,view,vb,owner=owner,total_budget=cap)
        assert y.independently_optimal and y.cardinality==1;receipts.append(('maximum_cardinality',y.status,y.work))
        focus=('конь','материал_фигуры')
        f=load('focus_topk').qualified_focus_topk(actual,view,vb,owner=owner,total_budget=cap,focus=focus)
        g=load('source_set_topk').qualified_source_set_topk(actual,view,vb,owner=owner,total_budget=cap,focus=focus)
        for tag,z in (('focused_objects',f),('focused_source_sets',g)):
            assert z.ranking_complete and {a.object for a in z.alternatives}=={'дерево','медь'} and z.epistemic_kind=='competing_structural_hypotheses'
            receipts.append((tag,z.status,z.work))
    elif profile=='source_diagnostics':
        pin,c=catalog('Б')
        r=load('qualified_source_read').read_qualified_sources(w,query,binding=binding,catalog=c,pin=pin,laws=laws,total_work_units=cap,mode='shared_masks')
        authority(r,r.work_units);assert r.status=='conditional_source_diagnostic'
        receipts.append(('source_diagnostic',r.status,r.work_units))
        cuts=load('nested_source_cuts').minimal_source_cuts(w,query,target='дерево',binding=binding,catalog=c,pin=pin,laws=laws,total_work_units=cap)
        authority(cuts,cuts.work);assert cuts.complete
        receipts.append(('source_cuts',cuts.status,cuts.work))
        cc=load('context_comparison');cg=load('context_comparison_groups')
        intent=cc.ContextComparisonIntent(owner,w.version,('конь',),tuple(cc.ScopeReadSpec(s,w.scope_versions[s],(cc.ScopeRoleConstraint(laws[0].head),)) for s in ('А','Б','В')))
        g=cg.read_context_comparison_groups(binding,w,intent,budget=cap)
        authority(g,g.work_units);assert g.complete_all_slots and g.groups_independently_verified and g.final_owner_pin_verified
        receipts.append(('context_groups',g.status,g.work_units))
    elif profile in ('native_readonly_preflight','native_hard_abi_preflight'):
        ex=load('extraction');native=load('goa_native');bridge=load('goa_native_bridge')
        req=ex.GraphRequest(owner,w.version,'Б',(laws[0].head,),subjects=('конь',),expected_scope_version=w.scope_versions['Б'])
        vb=ex.ExtractionBudget(max_work_units=cap,max_edges=32,max_nodes=32,max_seeds=8,max_roles=8,max_rows=32)
        view=ex.extract_view(w,req,vb,owner=owner);r=proofs.reason(view,query,budget=cap,current_owner=owner,current_generation=w.version,current_scope_version=w.scope_versions['Б'],current_law_versions=w.scope_versions);assert r.status=='fact'
        cue=(1.,)+(0.,)*63 # detached test cue, never actual geometry/source identity
        adapter=bridge.ReasonViewOwner(owner=owner,get_map=lambda:w,view=view,result=r,cue64=cue,operator='fact',uncertainty=0.,rules=(),extraction_budget=vb,reason_budget=cap,resolve_lanes=lambda fact:())
        # Actual current HKB proof verified; no owner-certified native
        # geometry/acquisition association exists, mandatory refusal.
        out=adapter.readout()
        try:out.issue(adapter.request)
        except ValueError as e:assert 'geometry binding' in str(e);receipts.append(('native_readout','missing_binding_refused',0))
        else:raise AssertionError('unbound native geometry accepted')
        assert adapter.last_verification and adapter.last_verification.accepted
        quote=native.quote_native_inventory('nested',2,0,64);assert quote.page_references_upper==2*19*64
        receipts.append(('inventory_quote','read_only',quote.page_references_upper))
        assert not any(m.startswith('ziwago') or m=='numpy' for m in sys.modules)
        if profile=='native_hard_abi_preflight':
            abi=load('native_inventory_abi')
            expected={k:v['expected_sha256'] for k,v in inv['reviewed_abi_dynamic_targets'].items()}
            assert abi._PINS==expected and all(v['matches'] for v in inv['reviewed_abi_dynamic_targets'].values())
            # No actual stock modules/owner in isolated package. Do not
            # fabricate bank or claim NativeInventoryABI.check success.
            receipts.append(('hard_abi_source_pins','matched_pinned_tree',len(expected)))
            receipts.append(('hard_abi_runtime','unsupported_external_stock_not_packaged',0))
        else:
            assert PKG+'.native_inventory_abi' not in sys.modules
            receipts.append(('no_cap_abi','not_instantiated',0))
    elif profile=='law_fit_diagnostic':
        a=load('law_fit_audit').check_fit_metadata(binding,w,laws[0])
        assert a.status=='unbound' and not a.current_fit and not a.learner_origin_verified and not a.empirical_law_authority
        receipts.append(('original_chess_law_fit','unbound_no_authority',0))
    elif profile in ('public_dispatch_full','native_resource_dispatch_optional'):
        fast=load('fast_menu');menu=load('cognitive_menu')
        # Full fallback is present only in this broader source profile.
        r=fast.dispatch(w,fast.RelationIntent(owner,w.version,'Б',query,laws),budget=cap,hkb_binding=binding)
        authority(r,r.charged);assert r.status=='fact'
        receipts.append(('strict_with_laws_full_fallback',r.status,r.charged))
        ex=load('extraction');req=ex.GraphRequest(owner,w.version,'Б',tuple(r.name for r in w.roles),subjects=('конь','пуговица'),expected_scope_version=w.scope_versions['Б'])
        x=menu.dispatch(w,menu.GraphIntent(req),budget=cap,hkb_binding=binding);authority(x,x.charged);assert x.status=='compatibility_witness'
        receipts.append(('public_graph',x.status,x.charged))
        if profile=='native_resource_dispatch_optional':
            stock=load('stock_resource');f=stock.intent_fingerprint(fast.RelationIntent(owner,w.version,'Б',query,laws,mode='hkb_visible'));assert len(f)==64
            receipts.append(('resource_metadata','fingerprint_only',0))
    else:raise ValueError(profile)
    assert w.version==before
    loaded=[]
    for name,module in sys.modules.copy().items():
        if name==PKG or name.startswith(PKG+'.'):
            file=Path(module.__file__).resolve();assert file.is_relative_to(root.resolve()),(name,file)
            short='__init__' if name==PKG else name[len(PKG)+1:];assert short in p['modules'],(name,short)
            loaded.append(short)
    assert not any(x.startswith(('anytime_snapshot','recursive_snapshot')) for x in sys.modules)
    return dict(profile=profile,ok=True,loaded=sorted(loaded),unloaded=sorted(set(p['modules'])-set(loaded)),receipts=receipts,
                imported_external=sorted(x for x in sys.modules if x.startswith(('hkb','ziwago','numpy','torch','anytime_snapshot','recursive_snapshot'))))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repo',required=True);parser.add_argument('--inventory',default=str(HERE/'PROFILE_GY22_INVENTORY.json'));parser.add_argument('--reference',required=True);parser.add_argument('--output',default=str(HERE/'PROFILE_GY22_SMOKE_RESULTS.json'));args=parser.parse_args()
    inv=json.loads(Path(args.inventory).read_text());records=[]
    # Only profile source files are materialized in a temp dir; no raw
    # benchmark/test/HKB package copy and no runtime installation.
    for name,p in inv['profiles'].items():
        with tempfile.TemporaryDirectory(prefix='goa-profile-') as tmp:
            root=Path(tmp);pkg=root/PREFIX;pkg.mkdir(parents=True)
            for m in p['modules']:
                item=inv['sources'][m];raw=git(args.repo,'show',inv['commit']+':'+item['path'])
                assert hashlib.sha256(raw).hexdigest()==item['sha256']
                (pkg/(m+'.py')).write_bytes(raw)
            script=str(Path(__file__).resolve())
            proc=subprocess.run([sys.executable,'-I',script,'--child',name,tmp,args.inventory,args.reference],capture_output=True,text=True)
            if proc.returncode:
                records.append(dict(profile=name,ok=False,error=proc.stderr[-5000:],stdout=proc.stdout[-1000:]))
            else:records.append(json.loads(proc.stdout))
        print(name,records[-1]['ok'],len(records[-1].get('loaded',[])),records[-1].get('receipts',records[-1].get('error')))
    Path(args.output).write_text(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        # -I drops script directory from imports, so re-add only analysis
        # script path for this bootstrap module (not GOA package source).
        print(json.dumps(child(*sys.argv[2:]),ensure_ascii=False))
    else:main()
