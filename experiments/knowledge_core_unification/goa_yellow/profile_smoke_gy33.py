"""Fresh isolated source profile smokes for exact GY33, no runtime or reveal."""
import argparse,sys,json,importlib,subprocess,tempfile,time
from pathlib import Path
from dataclasses import asdict,replace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import profile_smoke_gy28 as old
from profile_inventory_gy33 import PREFIX,PKG,sha,blob,git,source_bytes

NEW={'large_cardinality_byte_limit_direct','observed_conjunctive_direct','observed_factorized_direct',
'observed_treewidth_direct','observed_order_planner_direct','finite_hypothetical_direct',
'hypothetical_lifecycle_direct','frozen_shadow_guard_direct','frozen_filtered_portable_direct',
'fixture_voi_menu_issuer_direct','typed_voi_advisory_direct'}

def check_new(profile,root,inventory,reference,*,already_loaded=False):
    p=inventory['profiles'][profile];root=Path(root);sys.path.insert(0,str(root));sys.dont_write_bytecode=True
    pkg=root/PREFIX
    assert pkg.resolve() not in [Path(x or '.').resolve() for x in sys.path]
    def load(n):return importlib.import_module(PKG+'.'+n)
    for n in p['roots']:load(n)
    out=[];worlds=[];cap=1000000;owner='source-profile';S='held'
    if profile.startswith('frozen_'):
        G=load('frozen_voi_shadow_guard')
        policy=G.load_frozen_guarded(pkg/'U16_FROZEN_SWITCH_POLICY.json')
        shadow=load('frozen_voi_shadow')
        # Synthetic aggregate only; no HKB current-demand assertion.
        f=dict(role='mode',reach=1,completion=0.5,cheapest=17,pair=0,guard=1,guaranteed=0,terminal=0,guard_paths=0,guard_total=2,upper=0)
        if profile=='frozen_shadow_guard_direct':
            result=G.suggest_guarded((f,),policy)
            assert result==shadow.suggest((f,),policy)
            fn=G.suggest_guarded
        else:
            P=load('frozen_voi_zero_filter_shadow_guard_portable')
            result=P.suggest_filtered_guarded((f,),policy,learn=True)
            assert result.suggested_index is None and type(result) is shadow.ShadowSuggestion
            fn=P.suggest_filtered_guarded
        for bad in (b'',policy+b'0',b'0'*len(policy)):
            try:fn((f,),bad)
            except ValueError:pass
            else:raise AssertionError('malformed bytes admitted')
        assert not result.execution_permitted and not result.production_admitted
        assert 'frozen_voi_shadow' not in sys.modules and not hasattr(result,'world')
        out.append(('detached_shadow',result.status,result.reason,result.inference_work,sha(policy),'three_malformed_inputs_refused'))
    else:
        h=old.actual_core(Path(reference))
        b=load('hkb_direct').bind_hkb_read(h.read)
        def track(w):worlds.append((w,w.version));return w
        def pin(w,laws,scope=S):return load('law_catalog').caller_catalog_pin(b,w,laws,owner=owner,context=scope)[0]
        def flags(x):
            assert not any(getattr(x,k,False) for k in ('execution_permitted','write_permitted','hkb_write_permitted','native_authority','production_admitted','empirical_law_authority'))
        is_public=profile.startswith('public_dispatch_')
        def dispatch(w,i):return load('cognitive_menu').dispatch(w,i,budget=cap,hkb_binding=b)
        if profile=='large_cardinality_byte_limit_direct' or profile=='public_dispatch_full':
            mod=load('large_cardinality_admission');e=load('extraction')
            rows=tuple(h.Fact(f'k{i:02d}-ю','local','a','f','d' if i<9 else 'e',f's{i:02d}') for i in range(16))
            w=track(h.Map({'a':'T','d':'T','e':'T'},(h.Role('f','T','T',True),),rows))
            req=e.GraphRequest(owner,w.version,'local',('f',),subjects=('a',),expected_scope_version=w.scope_versions['local'])
            def call(mode,bytecap=None,units=cap):
                task=mod.LargeCardinalityIntent(req,16,digest_mode=mode,max_serialized_view_bytes=bytecap)
                if is_public:return load('cognitive_menu').dispatch(w,task,budget=units,hkb_binding=b)
                return mod.read_large_cardinality(w,task,budget=units,cap=units,binding=b)
            helper=PKG+'.view_digest_buffered'
            assert helper not in sys.modules
            legacy=call('legacy');assert legacy.independently_certified and legacy.result.cardinality==9
            assert helper not in sys.modules
            size=len(json.dumps(asdict(legacy.query_view),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            under=call('streaming',size,0)
            assert not under.independently_certified and helper not in sys.modules
            got=call('streaming',size);assert got==legacy and helper in sys.modules
            bad=call('streaming',size-1);assert bad.reason=='serialized_view_byte_limit' and not bad.independently_certified
            assert bad.result is None and bad.query_view is None and bad.view_digest is None and bad.audit_receipt is None
            flags(got);flags(bad)
            out.append(('byte_capped_cardinality',got.status,got.charged,size,got.view_digest,bad.reason,bad.charged))
        if profile.startswith('observed_') or is_public:
            C=load('observed_conjunctive')
            domains=tuple(tuple(f'{x}{j}' for j in range(2)) for x in 'abc')
            rows=tuple(h.Fact(f'k{j}-{u}-{v}',S,u,f'r{j}',v,'src') for j in range(2) for u in domains[j] for v in domains[j+1])
            w=track(h.Map({x:'T' for d in domains for x in d},tuple(h.Role('r'+str(i),'T','T',False) for i in range(2)),rows))
            pattern=C.PatternIntent(owner,w.version,S,w.scope_versions[S],tuple(C.PatternVariable(x,'T',d) for x,d in zip('abc',domains)),(C.PatternAtom('a','r0','b'),C.PatternAtom('b','r1','c')))
            if is_public or profile=='observed_conjunctive_direct':
                r=dispatch(w,load('cognitive_menu').ObservedConjunctiveIntent(pattern)).result if is_public else C.read_observed_patterns(b,w,pattern,budget=cap)
                assert len(r.patterns)==8;flags(r);out.append(('observed_conjunctive',r.status,len(r.patterns),r.work_units))
            if is_public or profile=='observed_factorized_direct':
                F=load('observed_factorized');task=F.FactorizedIntent(pattern,('b',),True,expand_all=True)
                r=dispatch(w,load('cognitive_menu').ObservedFactorizedIntent(task,'separator_adaptive','support_keys')).result if is_public else F.read_factorized_patterns(b,w,task,budget=cap,method='separator_adaptive',qualification='support_keys')
                assert r.count_independently_verified and r.blocks_independently_verified and r.expansion_independently_verified and r.pattern_count==len(r.expanded_patterns)==8
                flags(r);out.append(('observed_factorized',r.status,r.pattern_count,r.work_units,len(r.blocks)))
            if is_public or profile=='observed_treewidth_direct':
                T=load('observed_treewidth');task=T.TreewidthIntent(pattern,('a','c','b'),True,expand_all=True)
                r=dispatch(w,load('cognitive_menu').ObservedTreewidthCountIntent(task)).result if is_public else T.read_treewidth_count(b,w,task,budget=cap)
                assert r.count_independently_verified and r.decomposition_independently_verified and r.expansion_independently_verified and r.pattern_count==len(r.expanded_patterns)==8
                flags(r);out.append(('observed_width2',r.status,r.pattern_count,r.work_units,r.width))
            if profile=='observed_order_planner_direct':
                M=load('observed_order_planner')
                r=M.read_planned_treewidth_count(b,w,M.PlannedTreewidthIntent(pattern,'any_width2_order',criterion='arc_bound',include_tables=True,expand_all=True),budget=cap)
                assert r.plan_independently_verified and r.arc_domains_independently_verified and r.plan.exact_minimum_bound_verified and r.count_independently_verified and r.pattern_count==8
                flags(r);out.append(('observed_order_planner',r.status,r.pattern_count,r.work_units,r.plan.order,r.plan.structural_bound))
        if profile in ('finite_hypothetical_direct','hypothetical_lifecycle_direct') or is_public:
            H=load('regular_hypothetical')
            entities={f'x{i}':'T' for i in range(6)}|{'yes':'Flag','no':'Flag'}
            roles=tuple(h.Role(p,'T','T',False) for p in ('edge','reach','step','jump'))+(h.Role('g','T','Flag',True),)
            rows=tuple(h.Fact(f'f{i}',S,f'x{a}','edge',f'x{z}',f'e{i}') for i,(a,z) in enumerate(((0,1),(1,0))))
            w=track(h.Map(entities,roles,rows));q=load('proofs').Query('x0','reach')
            laws=(h.Law('fold',('step',),'reach'),h.Law('advance',('edge','reach'),'step',guard=('g','yes')))
            ps=(H.Proposal('guardYES','x0','g','yes'),H.Proposal('guardNO','x0','g','no'),H.Proposal('local','x1','reach','x5'),H.Proposal('path','x0','edge','x2'),H.Proposal('distal','x2','reach','x5'))
            op=pin(w,laws)
            if is_public:
                x=dispatch(w,load('cognitive_menu').RecursiveHypotheticalIntent(op,laws,q,'x5',ps,True,'symbolic'));r=x.result
            else:r=H.minimal_hypothetical_completion(b,w,op,q,laws,target='x5',proposals=ps,declared_universe=True,total_work_units=cap)
            assert r.complete and {frozenset(x.proposal_ids) for x in r.plans}=={frozenset(('guardYES','local')),frozenset(('guardYES','path','distal'))}
            assert H.verify_hypothetical_completion(b,w,op,q,laws,r,target='x5',proposals=ps,declared_universe=True,total_work_units=cap).ok
            flags(r);out.append(('finite_hypothetical',r.status,len(r.plans),r.work))
            if profile=='hypothetical_lifecycle_direct':
                L=load('hypothetical_lifecycle')
                new=track(w.revise(add=(h.Fact('actual-guard',S,'x0','g','yes','external-guard'),h.Fact('actual-path',S,'x0','edge','x2','external-path'))))
                np=pin(new,laws);kw=dict(target='x5',proposals=ps,total_work_units=cap,reissued_proposals=ps,declared_universe=True,method='symbolic')
                now=L.track_hypothetical_lifecycle(b,w,op,laws,r,new,np,laws,q,**kw)
                assert now.complete and now.prior_receipt_current_rejected and now.current_goal_status=='unknown'
                assert {frozenset(z.proposal_ids) for z in now.remaining_completion.plans}=={frozenset(('local',)),frozenset(('distal',))}
                assert L.verify_hypothetical_lifecycle(b,w,op,laws,r,new,np,laws,q,now,**kw).ok
                flags(now);out.append(('hypothetical_current_lifecycle',now.status,now.work,now.current_goal_status,len(now.remaining_completion.plans)))
        if profile in ('fixture_voi_menu_issuer_direct','typed_voi_advisory_direct'):
            M=load('fixture_voi_action_menu');F1='fit1';F2='fit2'
            entities={x:'node' for x in ('s','u','v','m','n','z','x','y')}|{'day':'flag','night':'flag','other':'flag'}
            roles=tuple(h.Role(p,'node','node',True) for p in ('a','b','h'))+(h.Role('mode','node','flag',True),)
            raw=[('u.g','u','mode','day','u/guard'),('v.g','v','mode','night','v/guard'),('v.b','v','b','n','v/body'),('n.a','n','a','z','n/body'),('m.b','m','b','z','m/body'),('s.a','s','a','m','s/body')]
            common=[h.Fact(k,S,u,r,v,source) for k,u,r,v,source in raw]
            srcs=[]
            for scope in (F1,F2):
                for i,(r,v) in enumerate((('a','m'),('b','n'),('h','z'),('mode','day'),('a','m'))):
                    src=f'{scope}/src{i}';srcs.append(src)
                    common.append(h.Fact(f'{scope}/row{i}',scope,'x' if i!=4 else 'y',r,v,src))
            w=track(h.Map(entities,roles,tuple(common)))
            held=(h.Fact('s.g',S,'s','mode','night','s/guard'),h.Fact('u.a',S,'u','a','m','u/body'))
            provider=track(w.revise(add=held))
            req=(M.RequestedSlot('s','mode','flag'),M.RequestedSlot('u','a','node'))
            args=dict(owner=owner,generation=w.version,context=S,scope_version=w.scope_versions[S],requested=req,withheld_keys=frozenset(f.key for f in held),budget=4096)
            issue=M.issue_fixture_action_menu(b,w,provider,**args)
            assert issue.status=='advertised' and issue.authority and not w.lookup(S,'u','a')
            assert M.issue_fixture_action_menu(b,w,w,**args).authority is None
            out.append(('fixture_menu_issued',issue.status,issue.work,len(issue.authority.menu.offers),'without_provider_execution'))
            if profile=='typed_voi_advisory_direct':
                A=load('typed_voi_advisory');P=load('frozen_voi_zero_filter_shadow_portable');shadow=load('frozen_voi_shadow')
                assert A.ShadowSuggestion is P.ShadowSuggestion is shadow.ShadowSuggestion and 'frozen_voi_shadow' not in sys.modules
                fits=tuple((s,w.scope_versions[s]) for s in (F1,F2));sources=tuple(sorted(srcs))
                laws=(h.Law('daylaw',('a','b'),'h',guard=('mode','day'),sources=sources,fit_versions=fits),
                     h.Law('nightlaw',('b','a'),'h',guard=('mode','night'),sources=sources,fit_versions=fits))
                p0=pin(w,laws);qs=tuple(load('proofs').Query(s,'h') for s in ('s','u','v'));policy=load('frozen_voi_shadow_guard').load_frozen_guarded(pkg/'U16_FROZEN_SWITCH_POLICY.json')
                args=dict(pin=p0,laws=laws,queries=qs,menu_authority=issue.authority,policy_bytes=policy,budget=8192,mode='filtered_frozen')
                got=A.advise_current_fixture_voi(b,w,**args)
                assert got.status=='qualified_frozen_advisory' and (got.baseline_index,got.suggested_index)==(0,1)
                assert got.actual_current_demand_checked and got.fixture_availability_advertised and not got.future_observation_verified and not got.source_authority
                flags(got)
                bad=A.advise_current_fixture_voi(b,w,**(args|{'budget':0}))
                assert not bad.actual_current_demand_checked and bad.offer is None and not bad.features
                out.append(('typed_fixture_advisory',got.status,got.work,got.cost.selection,got.baseline_index,got.suggested_index,issue.work,'no_reveal_or_authority'))
    for w,prior in worlds:assert w.version==prior
    assert not any(x.startswith(('ziwago','torch','numpy')) for x in sys.modules)
    return out

def child(repo,profile,root,inventory_path,reference,manifest):
    inv=json.loads(Path(inventory_path).read_text());p=inv['profiles'][profile]
    start=time.perf_counter()
    if profile in NEW:
        out=dict(profile=profile,ok=True,receipts=check_new(profile,root,inv,reference))
    else:
        out=old.child(repo,profile,root,inventory_path,reference,manifest)
        if profile in ('public_dispatch_full','public_dispatch_legacy_only'):
            out['receipts']+=check_new(profile,root,inv,reference,already_loaded=True)
    loaded=[]
    for name,module in sys.modules.copy().items():
        if name==PKG or name.startswith(PKG+'.'):
            file=Path(module.__file__).resolve();assert file.is_relative_to(Path(root).resolve()),(name,file)
            short='__init__' if name==PKG else name[len(PKG)+1:];assert short in p['modules'],(name,short);loaded.append(short)
    out.update(loaded=sorted(loaded),unloaded=sorted(set(p['modules'])-set(loaded)),child_seconds=time.perf_counter()-start)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--inventory',required=True);p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--profile',action='append');a=p.parse_args()
    inv=json.loads(Path(a.inventory).read_text());records=[]
    for name,profile in inv['profiles'].items():
        if a.profile and name not in a.profile:continue
        with tempfile.TemporaryDirectory(prefix='goa-gy33-profile-') as tmp:
            root=Path(tmp);pkg=root/PREFIX;pkg.mkdir(parents=True)
            for m in profile['modules']:
                raw=source_bytes(a.repo,inv,inv['sources'][m]);(pkg/(m+'.py')).write_bytes(raw)
            if name in ('frozen_shadow_guard_direct','frozen_filtered_portable_direct','typed_voi_advisory_direct'):
                record=inv['frozen_policy'];raw=source_bytes(a.repo,inv,record);(pkg/'U16_FROZEN_SWITCH_POLICY.json').write_bytes(raw)
            proc=subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),'--child',a.repo,name,tmp,a.inventory,a.reference,a.manifest],capture_output=True,text=True)
            if proc.returncode:records.append(dict(profile=name,ok=False,error=proc.stderr[-5000:],stdout=proc.stdout[-1000:]))
            else:records.append(json.loads(proc.stdout))
        print(name,records[-1]['ok'],len(records[-1].get('loaded',[])),records[-1].get('receipts',records[-1].get('error')),flush=True)
    Path(a.output).write_text(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':print(json.dumps(child(*sys.argv[2:]),ensure_ascii=False))
    else:main()
