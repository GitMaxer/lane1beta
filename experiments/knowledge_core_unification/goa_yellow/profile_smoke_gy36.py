"""Fresh minimal exact GY36 source-only profile smokes, no runtime."""
import argparse,sys,json,importlib,subprocess,tempfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import profile_smoke_gy33 as old
from profile_inventory_gy36 import PREFIX,PKG,sha,blob,git,source_bytes

NEW={'fast_observed_sufficient_ladder','fast_observed_sufficient_head_only','observed_sufficient_direct','observed_cutset_direct',
     'observed_distinct_sources_direct','observed_source_capacity_direct','hypothetical_conflicts_direct','hypothetical_joint_prune_direct',
     'regular_goal_overlays_direct','regular_insertion_impact_direct','g94_external_diagnostic_source'}

def check_new(profile,root,inventory,reference,orange,g94manifest):
    p=inventory['profiles'][profile];root=Path(root);sys.path.insert(0,str(root));sys.dont_write_bytecode=True
    pkg=root/PREFIX
    assert pkg.resolve() not in [Path(x or '.').resolve() for x in sys.path]
    def load(n):return importlib.import_module(PKG+'.'+n)
    records=[];worlds=[];owner='gy36-source-profile';S='held';cap=1000000
    if profile=='g94_external_diagnostic_source':
        # Source-only profile contains only GOA __init__ + detached checker;
        # original pinned Orange fixture loaded externally, no consumer/native.
        o=Path(orange).resolve();raw=Path(g94manifest).read_bytes()
        assert sha(raw)=='680c9680af8ca433e8d4fa3901b19df0409536bc18229d10bc9be9ebbd3cfeef'
        manifest=json.loads(raw);assert len(manifest['files'])==64
        for row in manifest['files']:assert blob((o/row['path']).read_bytes())==row['blob']
        sys.path.insert(1,str(o));P=load('g94_detached_probe')
        from experiments.knowledge_core_unification.goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture
        from experiments.knowledge_core_unification.goa_orange_integration.geometry_advisory import issue_geometry_advisory
        b,s,r,t,u,basis,m,f,rev=fixture();raw=b.dumps();ns=b._owner.namespace;plans=(m,f,rev)
        a=issue_geometry_advisory(b,namespace=ns,plans=plans)
        z=P.review_current_g94(b,expected_body=b,namespace=ns,plans=plans,wire=a.wire,max_reissue_reads=64,max_audit_reads=64)
        assert z.status=='separate_current_geometry_diagnostic' and not z.execution_permitted and not z.source_authenticated
        assert z.reissue_actual_calls==z.audit_actual_calls==7 and z.zero_query_cues==7 and b.dumps()==raw
        assert not any(n.startswith(('ziwago','torch')) for n in sys.modules)
        records.append(('external_g94_current_diagnostic',z.status,z.reissue_actual_calls,z.audit_actual_calls,z.proofs,'no_cross_authority_binding'))
        return records
    for n in p['roots']:load(n)
    h=old.old.actual_core(Path(reference));b=load('hkb_direct').bind_hkb_read(h.read)
    def track(w):worlds.append((w,w.version));return w
    def pin(w,laws,scope=S):return load('law_catalog').caller_catalog_pin(b,w,laws,owner=owner,context=scope)[0]
    def flags(x):assert not any(getattr(x,k,False) for k in ('execution_permitted','write_permitted','hkb_write_permitted','hkb_support_qualified','native_authority','production_admitted','empirical_law_authority','empirical_independence'))
    public=profile.startswith('public_dispatch_')
    def dispatch(w,i):return load('cognitive_menu').dispatch(w,i,budget=cap,hkb_binding=b)
    if profile.startswith('fast_observed_sufficient_') or profile=='observed_sufficient_direct' or public:
        raw=(Path(reference)/'examples/chess.json').read_bytes();assert sha(raw)==old.old.CHESS_SHA
        obj=json.loads(raw);w=track(h.Map.load(obj['map']));laws=(h.Law.load(obj['laws'][0]),)
        F=load('fast_menu') if profile!='observed_sufficient_direct' else None
        T=load('cognitive_types');Q=load('proofs').Query
        def call(qb,lim=cap,mode='slot',world=w):
            pp=pin(world,laws,qb['scope']);task=T.ObservedSufficientTask(pp,laws,Q(qb['subject'],qb['head']),T.OBSERVED_SUFFICIENT_OBJECTIVE)
            if public:return load('cognitive_menu').dispatch(world,task,budget=lim,hkb_binding=b)
            if F is not None:return F.dispatch(world,task,budget=lim,hkb_binding=b)
            return load('observed_sufficient').read_observed_sufficient(b,world,task,owner=owner,budget=lim,mode=mode)
        if profile.startswith('fast_observed_sufficient_'):
            assert all(PKG+'.'+n not in sys.modules for n in ('observed_sufficient','cognitive_menu','logical_orchestration','samecall_logical_reuse'))
        qb=obj['queries'][1]
        z=call(qb);r=z if profile=='observed_sufficient_direct' else z.result
        assert r.status=='observed_sufficient' and not r.conditional_attempted and r.observation.complete_observation_slot
        flags(r);records.append(('observed_sufficient_current',r.status,r.work,r.values))
        # Actual controlled external positive conflicting row in same typed
        # fixture scope; no GOA write or conditional fallback.
        conflict=track(w.revise(add=(h.Fact('external-profile-conflict',qb['scope'],qb['subject'],qb['head'],'медь','external-fixture'),)))
        cc=call(qb,world=conflict);cr=cc if profile=='observed_sufficient_direct' else cc.result
        assert cr.status=='observed_conflict' and not cr.conditional_attempted and not cr.values
        flags(cr);records.append(('observed_sufficient_conflict',cr.status,cr.work,cr.values))
        if profile.startswith('fast_observed_sufficient_'):
            assert PKG+'.observed_sufficient' in sys.modules
            assert all(PKG+'.'+n not in sys.modules for n in ('cognitive_menu','logical_orchestration','samecall_logical_reuse'))
            records.append(('fast_head_actual_loaded_modules',len([n for n in sys.modules if n.startswith(PKG+'.')])+1))
        if profile=='observed_sufficient_direct':
            for mode in ('catalog','view','legacy'):
                zz=call(qb,mode=mode);assert zz.status==r.status and zz.values==r.values;flags(zz)
                records.append(('observed_direct_'+mode,zz.status,zz.work))
        if profile=='fast_observed_sufficient_head_only':
            # Intentionally restricted profile; missing-head fallback is
            # outside packaged scope, not a purported semantic refusal.
            try:call(obj['queries'][0])
            except ImportError:records.append(('missing_head_outside_profile','fallback_module_not_packaged'))
            else:raise AssertionError('unexpected missing-head fallback in restricted profile')
            assert PKG+'.cognitive_menu' not in sys.modules
        else:
            zz=call(obj['queries'][0]);rr=zz if profile=='observed_sufficient_direct' else zz.result
            assert rr.status=='conditional_derived' and rr.conditional_attempted and rr.conditional_qualified
            flags(rr);records.append(('observed_sufficient_fallback',rr.status,rr.work,rr.values))
            if profile=='fast_observed_sufficient_ladder':
                assert PKG+'.logical_orchestration' in sys.modules and PKG+'.samecall_logical_reuse' in sys.modules and PKG+'.cognitive_menu' not in sys.modules
                records.append(('fast_full_ladder_actual_loaded_modules',len([n for n in sys.modules if n.startswith(PKG+'.')])+1))
    if profile=='observed_cutset_direct' or public:
        C=load('observed_conjunctive');T=load('observed_cutset')
        names='abcd';domains=tuple(tuple(f'{x}{j}' for j in range(2)) for x in names)
        edges=tuple((a,z) for a in range(4) for z in range(a+1,4))
        rows=tuple(h.Fact(f'k{i}-{u}-{v}',S,u,f'r{i}',v,'src') for i,(a,z) in enumerate(edges) for u in domains[a] for v in domains[z])
        w=track(h.Map({x:'T' for d in domains for x in d},tuple(h.Role('r'+str(i),'T','T',False) for i in range(len(edges))),rows))
        pattern=C.PatternIntent(owner,w.version,S,w.scope_versions[S],tuple(C.PatternVariable(x,'T',d) for x,d in zip(names,domains)),tuple(C.PatternAtom(names[a],f'r{i}',names[z]) for i,(a,z) in enumerate(edges)))
        task=T.CutsetIntent(pattern,('a',),('b','c','d'),True,expand_all=True)
        for method in ('condition_bucket','condition_grouped'):
            r=dispatch(w,load('cognitive_menu').ObservedCutsetCountIntent(task,method)).result if public else T.read_cutset_count(b,w,task,budget=cap,method=method)
            assert r.count_independently_verified and r.condition_coverage_independently_verified and r.expansion_independently_verified
            assert r.pattern_count==len(r.expanded_patterns)==16 and r.conditions_checked==r.cutset_universe==2
            if method=='condition_grouped':assert r.class_membership_independently_verified and r.group_count==1 and r.residual_computations==1
            flags(r);records.append(('cutset_'+method,r.status,r.pattern_count,r.work_units,r.conditions_checked,getattr(r,'group_count',None)))
    if profile in ('observed_distinct_sources_direct','observed_source_capacity_direct') or public:
        C=load('observed_conjunctive');D=load('observed_distinct_sources')
        rows=(h.Fact('r0s',S,'a','r0','b','S'),h.Fact('r1s',S,'b','r1','c','S'),h.Fact('r1t',S,'b','r1','c','T'),h.Fact('r2t',S,'c','r2','d','T'))
        names=tuple('abcd');w=track(h.Map({x:'T' for x in names},tuple(h.Role(f'r{i}','T','T',False) for i in range(3)),rows))
        def task(world):
            p=C.PatternIntent(owner,world.version,S,world.scope_versions[S],tuple(C.PatternVariable(x,'T',(x,)) for x in names),tuple(C.PatternAtom(names[i],f'r{i}',names[i+1]) for i in range(3)))
            return D.DistinctSourceIntent(p,names)
        q=task(w)
        if profile=='observed_distinct_sources_direct' or public:
            z=dispatch(w,load('cognitive_menu').ObservedSourceAllocationIntent(q,'distinct','augment_free_first')).result if public else D.qualify_distinct_sources(b,w,q,budget=cap,method='augment_free_first')
            assert z.qualified and z.current_pin_verified and z.deficit is not None and not z.choices
            flags(z);records.append(('source_distinct_hall_deficit',z.status,z.work_units,len(z.deficit.atoms),len(z.deficit.source_groups)))
        if profile=='observed_source_capacity_direct' or public:
            A=load('observed_source_capacity')
            def use(world,i):
                return dispatch(world,load('cognitive_menu').ObservedSourceAllocationIntent(i,'capacity','kuhn_free_first')).result if public else A.qualify_source_capacity(b,world,i,budget=cap,method='kuhn_free_first')
            z=use(w,q);assert z.capacity_independently_verified and (z.capacity,z.shortage)==(2,1) and len(z.matched)==2;flags(z)
            new=track(w.revise(add=(h.Fact('r0u',S,'a','r0','b','U'),)));r=use(new,task(new));assert r.capacity_independently_verified and (r.capacity,r.shortage)==(3,0);flags(r)
            records.append(('source_capacity_exact',z.status,z.capacity,z.shortage,z.work_units,r.capacity,r.shortage,r.work_units))
    if profile in ('hypothetical_conflicts_direct','hypothetical_joint_prune_direct','regular_goal_overlays_direct','regular_insertion_impact_direct') or public:
        H=load('regular_hypothetical') if profile!='regular_insertion_impact_direct' else None;Q=load('proofs').Query
        ents={f'x{i}':'T' for i in range(6)}|{'yes':'Flag','no':'Flag'}
        roles=tuple(h.Role(p,'T','T',False) for p in ('edge','reach','step','jump'))+(h.Role('g','T','Flag',True),)
        laws=(h.Law('fold',('step',),'reach'),h.Law('advance',('edge','reach'),'step',guard=('g','yes')))
        q=Q('x0','reach')
        if profile in ('hypothetical_conflicts_direct','hypothetical_joint_prune_direct') or public:
            w=track(h.Map(ents,roles,(h.Fact('a',S,'x0','edge','x1','src'),h.Fact('b',S,'x1','edge','x0','src'))))
            ps=(H.Proposal('yes','x0','g','yes'),H.Proposal('no','x0','g','no'),H.Proposal('seed','x1','reach','x5'),H.Proposal('duplicate-yes','x0','g','yes'))
            pp=pin(w,laws)
            if profile=='hypothetical_conflicts_direct' or public:
                C=load('hypothetical_conflicts')
                z=dispatch(w,load('cognitive_menu').RecursiveHypotheticalConflictIntent(pp,laws,q,'x5',ps,True,'conflicts','projected')).result if public else C.minimal_hypothetical_conflicts(b,w,pp,q,laws,target='x5',proposals=ps,total_work_units=cap,declared_universe=True,method='projected')
                assert z.complete and {frozenset(x.proposal_ids) for x in z.incompatible}=={frozenset(('yes','no')),frozenset(('duplicate-yes','no'))}
                assert C.verify_hypothetical_conflicts(b,w,pp,q,laws,z,target='x5',proposals=ps,total_work_units=cap,declared_universe=True,method='exhaustive').ok;flags(z)
                records.append(('hypothetical_minimal_conflicts',z.status,len(z.incompatible),z.work))
            if profile=='hypothetical_joint_prune_direct' or public:
                C=load('hypothetical_conflict_prune')
                z=C.joint_hypothetical_conflicts_and_completion(b,w,pp,q,laws,target='x5',proposals=ps,total_work_units=cap,declared_universe=True,method='pruned')
                assert z.complete and len(z.conflicts.incompatible)==2 and len(z.plans)==2 and C.verify_joint_hypothetical_diagnostic(b,w,pp,q,laws,z,target='x5',proposals=ps,total_work_units=cap,declared_universe=True).ok
                flags(z);records.append(('hypothetical_joint',z.status,len(z.conflicts.incompatible),len(z.plans),z.work))
        if profile=='regular_goal_overlays_direct' or public:
            G=load('regular_goal_overlays')
            raw=[('g0','x0','g','yes'),('g1','x1','g','yes'),('g2','x2','g','yes'),('g3','x2','g','no'),('t0','x0','reach','x4'),('t1','x1','reach','x3')]
            w=track(h.Map(ents,roles,tuple(h.Fact(k,S,x,role,z,'actual') for k,x,role,z in raw)))
            targets=('x3','x4','x5');ps=(H.Proposal('bridge','x0','edge','x1'),H.Proposal('other-bridge','x1','edge','x2'),H.Proposal('seed','x1','reach','x5'),H.Proposal('touch','x2','g','yes'),H.Proposal('bad-root-guard','x0','g','no'))
            pairs=(('bridge','other-bridge'),('bridge','seed'),('bridge','touch'));pp=pin(w,laws)
            kw=dict(targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=cap,method='packed_reverse',evidence='witness')
            z=dispatch(w,load('cognitive_menu').RecursiveGoalOverlayIntent(pp,laws,q,targets,ps,pairs,True,'packed_reverse','witness')).result if public else G.evaluate_hypothetical_goal_overlays(b,w,pp,q,laws,**kw)
            assert z.complete and z.current_goals==(('x3','unknown'),('x4','observed'),('x5','unknown'))
            by={x.proposal_ids:x for x in z.outcomes};assert dict(by['bridge','seed'].goals)['x5']=='hypothetically_available' and by['bridge','other-bridge'].status=='conflicting_overlay'
            kw.pop('method')
            assert G.verify_hypothetical_goal_overlays(b,w,pp,q,laws,z,**kw).ok
            flags(z);records.append(('goal_overlays',z.status,len(z.outcomes),len(z.current_goals),z.work))
        if profile=='regular_insertion_impact_direct':
            I=load('regular_insertion_impact');R=load('regular_recursive')
            rows=(h.Fact('a',S,'x0','edge','x1','src'),h.Fact('b',S,'x0','g','yes','src'),h.Fact('c',S,'x1','g','yes','src'))
            w=track(h.Map(ents,roles,rows));pp=pin(w,laws)
            closure=R.regular_recursive(b,w,pp,q,laws);assert closure.complete
            req=(I.ImpactRequest('q',pp,q,'x5',closure),);slots=(I.InsertionSlot(S,'x1','edge'),I.InsertionSlot(S,'x4','edge'))
            z=I.insertion_impact(b,w,laws,req,slots,total_work_units=cap)
            assert z.complete and I.verify_insertion_impact(b,w,laws,req,slots,z,total_work_units=cap).ok
            assert z.impacts[0].possibly_changed==('q',) and z.impacts[1].unchanged_logical==('q',)
            flags(z);records.append(('regular_insertion_impact',z.status,z.work,z.impacts[0].possibly_changed_upper_bound,z.impacts[1].possibly_changed_upper_bound))
    for w,prior in worlds:assert w.version==prior
    assert not any(x.startswith(('ziwago','torch','numpy')) for x in sys.modules)
    return records

def child(repo,profile,root,inventory_path,reference,manifest,orange,g94manifest):
    inv=json.loads(Path(inventory_path).read_text());p=inv['profiles'][profile];start=time.perf_counter()
    if profile in NEW:out=dict(profile=profile,ok=True,receipts=check_new(profile,root,inv,reference,orange,g94manifest))
    else:
        out=old.child(repo,profile,root,inventory_path,reference,manifest)
        if profile.startswith('public_dispatch_'):out['receipts']+=check_new(profile,root,inv,reference,orange,g94manifest)
    loaded=[]
    for name,module in sys.modules.copy().items():
        if name==PKG or name.startswith(PKG+'.'):
            file=Path(module.__file__).resolve();assert file.is_relative_to(Path(root).resolve()),(name,file)
            short='__init__' if name==PKG else name[len(PKG)+1:];assert short in p['modules'],(name,short);loaded.append(short)
    out.update(loaded=sorted(loaded),unloaded=sorted(set(p['modules'])-set(loaded)),child_seconds=time.perf_counter()-start)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--inventory',required=True);p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--orange',required=True);p.add_argument('--g94-manifest',required=True);p.add_argument('--dependency-path',action='append',default=[]);p.add_argument('--output',required=True);p.add_argument('--profile',action='append');a=p.parse_args()
    inv=json.loads(Path(a.inventory).read_text());records=[]
    # Only the explicitly external Orange G94 profile can import the extra
    # pytest dependency for author's fixture; all other source profiles use
    # the usual prior isolated actual HKB interface.
    for name,profile in inv['profiles'].items():
        if a.profile and name not in a.profile:continue
        with tempfile.TemporaryDirectory(prefix='goa-gy36-profile-') as tmp:
            root=Path(tmp);pkg=root/PREFIX;pkg.mkdir(parents=True)
            for m in profile['modules']:
                raw=source_bytes(a.repo,inv,inv['sources'][m]);(pkg/(m+'.py')).write_bytes(raw)
            if name in ('frozen_shadow_guard_direct','frozen_filtered_portable_direct','typed_voi_advisory_direct'):
                record=inv['frozen_policy'];raw=source_bytes(a.repo,inv,record);(pkg/'U16_FROZEN_SWITCH_POLICY.json').write_bytes(raw)
            cmd=[sys.executable,'-I',str(Path(__file__).resolve()),'--child',a.repo,name,tmp,a.inventory,a.reference,a.manifest,a.orange,a.g94_manifest]
            if name=='g94_external_diagnostic_source':cmd+=a.dependency_path
            proc=subprocess.run(cmd,capture_output=True,text=True)
            if proc.returncode:records.append(dict(profile=name,ok=False,error=proc.stderr[-5000:],stdout=proc.stdout[-1000:]))
            else:records.append(json.loads(proc.stdout))
        print(name,records[-1]['ok'],len(records[-1].get('loaded',[])),records[-1].get('receipts',records[-1].get('error')),flush=True)
    Path(a.output).write_text(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        for d in sys.argv[10:]:sys.path.append(d)
        print(json.dumps(child(*sys.argv[2:10]),ensure_ascii=False))
    else:main()
