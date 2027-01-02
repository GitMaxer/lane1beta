"""Fresh isolated source-only profiles on exact external HKB; no physics."""
import argparse,hashlib,importlib,importlib.util,json,subprocess,sys,tempfile,types,struct
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from profile_inventory_gy28 import PREFIX,PKG,BASE,CORE_SHA,CHESS_SHA,HKB_PIN,sha,blob,git,analyzer,source_bytes

OLD_SMOKE_SHA='f7af09860b55a46e0b80ba7d6c991f386a21b6e37ade20d5fb29a6c306a711f8'
OLD_PROFILES={'fast_visible_observed','fast_visible_observed_conservative','fast_lawless_strict','logical_conditional_core','structural_hypothesis','source_diagnostics','native_readonly_preflight','native_hard_abi_preflight','law_fit_diagnostic','native_resource_dispatch_optional'}

def old_smoke(repo,profile,root,inventory,reference):
    old=analyzer(repo);sys.modules['profile_inventory_gy22']=old
    raw=git(repo,'show',BASE+':'+PREFIX+'/profile_smoke_gy22.py');assert sha(raw)==OLD_SMOKE_SHA
    m=types.ModuleType('frozen_profile_smoke');m.__file__=str(Path(__file__))
    exec(compile(raw,m.__file__,'exec'),m.__dict__)
    result=m.child(profile,root,inventory,reference)
    if profile in ('native_readonly_preflight','native_hard_abi_preflight'):
        source=importlib.import_module(PKG+'.source_correlation')
        durable=importlib.import_module(PKG+'.source_durability')
        for ctor,kwargs,tag in (
            (source.SourceCorrelationVerifier,dict(authority=None,clock=None,owner=None,bank=None,
             read_reservation=None,read_commit=None,authenticate_reservation=None,authenticate_capture=None,
             authenticate_commit=None,current_cut=None),'source_correlation'),
            (durable.DurableSourceAudit,dict(authority=None,incarnation=None,owner=None,bank=None,clock=None,
             read_ledger=None,authenticate_prefix=None,authenticate_recovery=None,authenticate_current=None),'durable_source')):
            try:ctor(**kwargs)
            except ValueError as ex:result['receipts'].append((tag,'missing_external_authority_refused',str(ex)))
            else:raise AssertionError('missing source authority admitted')
        assert not any(x.startswith(('ziwago','numpy','torch')) for x in sys.modules)
    return result

def actual_core(ref):
    path=ref/'hkb/core.py';assert sha(path.read_bytes())==CORE_SHA
    spec=importlib.util.spec_from_file_location('external_hkb_core_profile',path)
    h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h)
    return h

def authored_modules(root,reference,manifest,inv):
    raw=Path(manifest).read_bytes();assert sha(raw)==inv['external_manifest_sha256']
    pins=json.loads(raw);assert pins['commit']==HKB_PIN and pins['files']==inv['external_manifest_blobs']
    for row in pins['files']:assert blob((reference/row['p']).read_bytes())==row['sha'],row['p']
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(reference))
    exp=importlib.import_module('experiments')
    if str(root/'experiments') not in exp.__path__:exp.__path__.append(str(root/'experiments'))
    h,g,b,w=(importlib.import_module(x) for x in ('hkb.core','hkb.geometry','experiments.benchmark','experiments.worlds'))
    for m,p in zip((h,g,b,w),('hkb/core.py','hkb/geometry.py','experiments/benchmark.py','experiments/worlds.py')):
        assert Path(m.__file__).resolve()==(reference/p).resolve()
    assert sha((reference/'hkb/core.py').read_bytes())==CORE_SHA
    return h,g,b,w

def recursive_fixture(h,query):
    # Existing test_regular_prefix_dispatch.make typed fixture, inlined solely
    # to avoid a test dependency in the source profile. Actual immutable HKB.
    es={'a':'A','a2':'A','b':'B','b2':'B','z':'V','y':'V','other':'V','yes':'Flag','no':'Flag'}
    roles=tuple(h.Role(p,d,t,False) for p,d,t in (
        ('ab','A','B'),('bb','B','B'),('ba','B','A'),('aa','A','A'),('h0','A','V'),
        ('h1','A','V'),('j0','B','V'),('j1','B','V'),('tA','A','V'),('tB','B','V')))+(
        h.Role('gA','A','Flag',True),h.Role('gB','B','Flag',True))
    facts=[('ab','a','ab','b','src-a'),('bb','b','bb','b2','src-b'),
        ('bb2','b','bb','b2','src-b-independent'),('ba','b2','ba','a2','src-c'),('aa','a2','aa','a','src-d'),
        ('ga','a','gA','yes','guard-a'),('gb','b2','gB','yes','guard-b'),
        ('terminal','b2','tB','y','term-source'),('direct','a','h0','z','root-source')]
    scope='specific-requested-scope';other='other-scope'
    rows=tuple(h.Fact(fid,scope,u,p,v,src) for fid,u,p,v,src in facts)
    rows+=(h.Fact('other-head',other,'a','h0','other','other-src'),
           h.Fact('other-guard',other,'a','gA','no','other-guard-source'))
    laws=(h.Law('left0',('ab','bb','j0'),'h0',guard=('gA','yes')),
          h.Law('left1',('ab','bb','j1'),'h0'),h.Law('left2',('ab','bb','j1'),'h1'),
          h.Law('right0',('ba','aa','h1'),'j0',guard=('gB','yes')),
          h.Law('right1',('ba','aa','h0'),'j1'),h.Law('seed0',('tB',),'j0'),h.Law('seed1',('tB',),'j1'))
    return h.Map(es,roles,rows),query('a','h0'),laws,scope

def child(repo,profile,root,inventory_path,reference,manifest):
    if profile in OLD_PROFILES:
        return old_smoke(repo,profile,root,inventory_path,reference)
    inv=json.loads(Path(inventory_path).read_text());p=inv['profiles'][profile]
    root=Path(root);ref=Path(reference).resolve();sys.path.insert(0,str(root));sys.dont_write_bytecode=True
    if profile=='fixture_law_external_issuer':
        h,geo,bench,worlds=authored_modules(root,ref,manifest,inv)
    else:h=actual_core(ref)
    def load(n):return importlib.import_module(PKG+'.'+n)
    for n in p['roots']:load(n)
    b=load('hkb_direct').bind_hkb_read(h.read);owner='source-profile';cap=100000
    receipts=[];worlds_checked=[]
    def authority(r,work=None):
        assert getattr(r,'execution_permitted',False) is False
        assert getattr(r,'write_permitted',False) is False
        if work is not None:assert 0<=work<=cap
    def track(w):worlds_checked.append((w,w.version));return w
    def chess():
        raw=(ref/'examples/chess.json').read_bytes();assert sha(raw)==CHESS_SHA
        obj=json.loads(raw);return track(h.Map.load(obj['map'])),tuple(h.Law.load(x) for x in obj['laws'])
    def recursive(mode,public=False):
        w,q,laws,scope=recursive_fixture(h,load('proofs').Query);track(w)
        pin,_=load('law_catalog').caller_catalog_pin(b,w,laws,owner=owner,context=scope)
        if mode=='prefix':
            if public:
                menu=load('cognitive_menu');c=menu.dispatch(w,menu.RecursiveIntent(pin,laws,q,'regular_right_shared_prefix'),budget=cap,hkb_binding=b)
                authority(c,c.charged);r=c.result
            else:
                r=load('regular_prefix').certified_prefix_regular(b,w,pin,q,laws,total_work_units=cap,query_wide=True,min_shared_prefix=2)
            authority(r,r.work);assert r.complete and r.status=='conditional_derived'
            assert [(x.object,x.status) for x in r.result.values]==[('y','conditional_law'),('z','observed')]
            v=load('regular_prefix_verify').verify_prefix_regular(b,w,laws,r.result,pin=pin,query=q,query_wide=True,min_shared_prefix=2)
            assert v.ok
            receipts.append(('shared_prefix',r.status,r.work))
        elif mode=='census':
            mod=load('regular_empty_census')
            if public:
                menu=load('cognitive_menu');c=menu.dispatch(w,menu.RecursiveWhyNotIntent(pin,laws,q,'other'),budget=cap,hkb_binding=b);authority(c,c.charged);r=c.result
            else:r=mod.read_right_empty_census(b,w,pin,q,laws,total_work_units=cap,target='other')
            authority(r,r.work);assert r.complete and r.status=='target_absent_questions_only'
            assert all(x.object is None and not w.lookup(scope,x.subject,x.predicate) for x in r.questions)
            assert mod.verify_right_empty_census(b,w,pin,q,laws,r,total_work_units=cap,target='other').ok
            receipts.append(('empty_census',r.status,r.work,len(r.questions)))
        else:
            mod=load('regular_why_not')
            if public:
                menu=load('cognitive_menu');c=menu.dispatch(w,menu.RecursiveWhyNotIntent(pin,laws,q,'other','attributed_shared'),budget=cap,hkb_binding=b);authority(c,c.charged);r=c.result
            else:r=mod.explain_right_why_not(b,w,pin,q,laws,total_work_units=cap,target='other',shared=True)
            authority(r,r.work);assert r.complete and r.status=='target_absent_questions_only'
            assert all(x.object is None and not w.lookup(scope,x.subject,x.predicate) for x in r.questions)
            assert mod.verify_right_why_not(b,w,pin,q,laws,r,total_work_units=cap,target='other').ok
            receipts.append(('attributed_why_not',r.status,r.work,len(r.questions)))
    def geometry(mode,public=False):
        w,laws=chess();e=load('extraction');q=(1.,)+(0.,)*63;role=laws[0].head
        req=e.GraphRequest(owner,w.version,'Б',(role,),cue=q,min_score=.5,expected_scope_version=w.scope_versions['Б'])
        n=e.NavigationBatch(owner,w.version,'Б',(e.NavigationSeed('конь',1,q),e.NavigationSeed('пуговица',1,q)))
        if mode=='sparse':
            i=load('navigation_read').NavigationIntent(req,max_seeds=4)
            if public:
                menu=load('cognitive_menu')
                first=menu.dispatch(w,menu.ScreenedNavigationIntent(i,'exact'),navigation=n,budget=cap,hkb_binding=b)
                second=menu.dispatch(w,menu.ScreenedNavigationIntent(i,'exact_sparse'),navigation=n,budget=cap,hkb_binding=b)
                authority(first,first.charged);authority(second,second.charged);a,c=first.result,second.result
            else:
                s=load('navigation_screen');a=s.read_screened_navigation(b,w,i,n,budget=cap,method='exact');c=s.read_screened_navigation(b,w,i,n,budget=cap,method='exact_sparse')
            def signature(r):return r.status,r.reason,r.alternatives,r.selected_batch_complete,r.invariant_values,r.identity_verified,r.execution_permitted
            assert signature(a.read)==signature(c.read) and c.verified_candidate_set and c.read.selected_batch_complete
            assert tuple(struct.pack('>d',v.score) for v in a.read.alternatives)==tuple(struct.pack('>d',v.score) for v in c.read.alternatives)
            assert not c.read.identity_verified and not c.read.execution_permitted
            receipts.append(('exact_sparse',c.read.status,c.work_units,len(c.read.alternatives)))
        else:
            m=load('navigation_multirole');i=m.MultiRoleNavigationIntent(req,(m.RoleReadConstraint(role),),max_seeds=1)
            if public:
                menu=load('cognitive_menu');x=menu.dispatch(w,menu.CompleteGeometryGateIntent(i,'early_sparse'),navigation=n,budget=cap,hkb_binding=b);authority(x,x.charged);r=x.result
            else:r=load('navigation_overflow_gate').read_complete_gate(b,w,i,n,budget=cap,method='early_sparse')
            assert r.status=='overflow_witness' and r.lower_bound==2 and r.exact_qualified_count is None and not r.hits and not r.role_partition
            assert r.current_pin_verified and not getattr(r,'identity_verified',False) and not getattr(r,'execution_permitted',False)
            receipts.append(('geometry_overflow',r.status,r.work_units,r.lower_bound))
    def cardinality(public=False,stream_pkg=True):
        m=load('large_cardinality_admission');e=load('extraction')
        rows=tuple(h.Fact(f'k{i:02d}-ю','local','a','f','d' if i<9 else 'e',f's{i:02d}') for i in range(16))
        w=track(h.Map({'a':'T','d':'T','e':'T'},(h.Role('f','T','T',True),),rows))
        req=e.GraphRequest(owner,w.version,'local',('f',),subjects=('a',),expected_scope_version=w.scope_versions['local'])
        has_mode=hasattr(m,'DIGEST_MODES');helper=PKG+'.view_digest_stream'
        assert helper not in sys.modules
        def call(mode,lim,binding=b):
            i=m.LargeCardinalityIntent(req,16,digest_mode=mode) if has_mode else m.LargeCardinalityIntent(req,16)
            if public:return load('cognitive_menu').dispatch(w,i,budget=lim,hkb_binding=binding)
            return m.read_large_cardinality(w,i,budget=lim,cap=lim,binding=binding)
        if has_mode:
            bad=call('streaming',0);assert not bad.independently_certified and bad.view_digest is None and helper not in sys.modules
            bad=call('streaming',cap,None);assert not bad.independently_certified and helper not in sys.modules
            receipts.append(('stream_before_success','unavailable_or_low_budget_no_import',0))
        legacy=call('legacy',cap);authority(legacy,legacy.charged)
        assert legacy.independently_certified and legacy.result.cardinality==9 and legacy.view_digest==legacy.query_view.view_digest and helper not in sys.modules
        receipts.append(('legacy_cardinality',legacy.status,legacy.charged,legacy.result.cardinality,legacy.view_digest))
        if has_mode:
            x=call('streaming',cap);authority(x,x.charged)
            if stream_pkg:
                assert x==legacy and helper in sys.modules
                receipts.append(('stream_cardinality',x.status,x.charged,x.result.cardinality,x.view_digest))
            else:
                assert x.reason=='streaming_digest_unavailable' and not x.independently_certified and x.query_view is None and x.view_digest is None and helper not in sys.modules
                receipts.append(('stream_not_packaged',x.reason,x.charged))
    if profile=='regular_shared_prefix_direct':recursive('prefix')
    elif profile=='regular_empty_census_direct':recursive('census')
    elif profile=='regular_why_not_direct':recursive('why_not')
    elif profile=='geometry_exact_sparse_direct':geometry('sparse')
    elif profile=='geometry_complete_overflow_direct':geometry('overflow')
    elif profile.startswith('large_cardinality_'):cardinality(stream_pkg=profile=='large_cardinality_stream_direct')
    elif profile=='fixture_law_external_issuer':
        split=worlds.generate(1000,1701);track(split.visible)
        issuer=load('u16_fixture_issuer').ExternalFixtureIssuer(h,geo,bench,worlds,ref,manifest,'profile-author-fixture')
        token=issuer.preissue(split,1701);rs,ss=issuer.execute(token,split)
        assert len(rs)==len(ss)==2
        verify=load('fixture_law_verify').verify_fixture_law
        budget=load('law_fit_audit').FitBudget(max_work_units=1000000,max_scope_rows=65536)
        for receipt,selection in zip(rs,ss):
            good=verify(b,split.visible,issuer.registry,receipt,selection,selection.law,total_work_units=1000000,fit_budget=budget)
            assert good.status=='fixture_current_verified' and good.active_original_issuance_verified and not good.production_authority and not good.empirical_law_authority
            bad=verify(b,split.visible,issuer.registry,replace(receipt),selection,selection.law,total_work_units=1000000,fit_budget=budget)
            assert bad.status=='refused'
            receipts.append(('actual_author_fixture_law',good.status,good.work,selection.law.key))
            receipts.append(('copied_law_receipt',bad.status,bad.reason))
    elif profile in ('public_dispatch_full','public_dispatch_legacy_only'):
        # Public modes and fast fallback explicitly tested on same isolated package.
        w,laws=chess();fast=load('fast_menu');r=fast.dispatch(w,fast.RelationIntent(owner,w.version,'Б',load('proofs').Query('конь',laws[0].head),laws),budget=cap,hkb_binding=b)
        authority(r,r.charged);assert r.status=='fact';receipts.append(('strict_full_fallback',r.status,r.charged))
        for mode in ('prefix','census','why_not'):recursive(mode,public=True)
        for mode in ('sparse','overflow'):geometry(mode,public=True)
        cardinality(public=True,stream_pkg=profile=='public_dispatch_full')
    else:raise ValueError(profile)
    for w,prior in worlds_checked:assert w.version==prior
    loaded=[]
    for name,module in sys.modules.copy().items():
        if name==PKG or name.startswith(PKG+'.'):
            file=Path(module.__file__).resolve();assert file.is_relative_to(root.resolve()),(name,file)
            short='__init__' if name==PKG else name[len(PKG)+1:]
            assert short in p['modules'],(name,short);loaded.append(short)
    assert not any(x.startswith(('anytime_snapshot','recursive_snapshot','ziwago','torch')) for x in sys.modules)
    if profile=='fixture_law_external_issuer':
        assert 'numpy' in sys.modules
        receipts.append(('external_author_numpy_version',sys.modules['numpy'].__version__))
    else:assert 'numpy' not in sys.modules
    return dict(profile=profile,ok=True,loaded=sorted(loaded),unloaded=sorted(set(p['modules'])-set(loaded)),receipts=receipts,
                imported_external=sorted(x for x in sys.modules if x.startswith(('hkb','ziwago','numpy','torch','anytime_snapshot','recursive_snapshot'))))

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--inventory',required=True);p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--overlay');p.add_argument('--output',required=True);p.add_argument('--profile',action='append')
    a=p.parse_args();inv=json.loads(Path(a.inventory).read_text());records=[]
    for name,profile in inv['profiles'].items():
        if a.profile and name not in a.profile:continue
        with tempfile.TemporaryDirectory(prefix='goa-profile-') as tmp:
            root=Path(tmp);pkg=root/PREFIX;pkg.mkdir(parents=True)
            for m in profile['modules']:
                raw=source_bytes(a.repo,inv,inv['sources'][m],a.overlay);(pkg/(m+'.py')).write_bytes(raw)
            proc=subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),'--child',a.repo,name,tmp,a.inventory,a.reference,a.manifest],capture_output=True,text=True)
            if proc.returncode:records.append(dict(profile=name,ok=False,error=proc.stderr[-5000:],stdout=proc.stdout[-1000:]))
            else:records.append(json.loads(proc.stdout))
        print(name,records[-1]['ok'],len(records[-1].get('loaded',[])),records[-1].get('receipts',records[-1].get('error')),flush=True)
    Path(a.output).write_text(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        print(json.dumps(child(*sys.argv[2:]),ensure_ascii=False))
    else:main()
