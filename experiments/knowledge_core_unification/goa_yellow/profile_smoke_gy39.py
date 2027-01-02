"""Fresh minimal exact GY39 source-only capability smokes (no native)."""
import argparse,sys,json,importlib,subprocess,tempfile,time
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import profile_smoke_gy36 as older
from profile_inventory_gy39 import PREFIX,PKG,sha,source_bytes

NEW={'canonical_lease_issue_only','canonical_lease_admitted_dispatch','fact_only_direct',
     'observed_source_stability_direct','observed_source_resilience_direct','typed_voi_post_bound_direct','typed_voi_post_shared_direct',
     'transitive_scc_direct','transitive_copy_cone_direct','transitive_shared_witness_direct',
     'transitive_outline_verbose_direct','transitive_outline_compact_direct','episodic_count_direct','projected_count_router_direct'}
GUARD={'fast_visible_observed','fast_observed_sufficient_ladder','fast_observed_sufficient_head_only','observed_conjunctive_direct',
       'observed_sufficient_direct','public_dispatch_full','public_dispatch_legacy_only'}
def new_checks(profile,root,inventory,reference):
    p=inventory['profiles'][profile];root=Path(root);sys.path.insert(0,str(root));sys.dont_write_bytecode=True
    pkg=root/PREFIX;assert pkg.resolve() not in [Path(x or '.').resolve()for x in sys.path]
    def load(n):return importlib.import_module(PKG+'.'+n)
    for n in p['roots']:load(n)
    h=older.old.old.actual_core(Path(reference));b=load('hkb_direct').bind_hkb_read(h.read);L=load('law_catalog')
    owner='gy39-source-profile';S='held';cap=1000000;records=[];worlds=[]
    def track(w):worlds.append((w,w.version));return w
    def pin(w,laws=(),scope=S):return L.caller_catalog_pin(b,w,laws,owner=owner,context=scope)[0]
    def flags(x):assert not any(getattr(x,k,False)for k in ('execution_permitted','write_permitted','hkb_write_permitted','hkb_support_qualified','native_authority','production_admitted','empirical_law_authority','empirical_independence','source_authority'))
    def dispatch(w,i):return load('cognitive_menu').dispatch(w,i,budget=cap,hkb_binding=b)
    public=profile.startswith('public_dispatch_')
    def ordinary():
        return track(h.Map({'a':'N','b':'N','c':'N'},(h.Role('r','N','N',True),h.Role('s','N','N',True)),
             (h.Fact('r1',S,'a','r','b','A'),h.Fact('r2',S,'a','r','b','B'),h.Fact('s1',S,'b','s','c','B'),h.Fact('s2',S,'b','s','c','C'))))
    def pattern(w):
        C=load('observed_conjunctive')
        return C.PatternIntent(owner,w.version,S,w.scope_versions[S],tuple(C.PatternVariable(v,'N',(x,))for v,x in zip('xyz','abc')),
                 (C.PatternAtom('x','r','y'),C.PatternAtom('y','s','z')))
    def badworld():
        calls=[]
        class Spoof(h.Fact):
            def __getattribute__(self,k):
                if k=='source':calls.append(k);return 'forged-source'
                return super().__getattribute__(k)
        w=track(h.Map({'a':'N','b':'N','c':'N'},(h.Role('r','N','N',True),h.Role('s','N','N',True)),
             (Spoof('r1',S,'a','r','b','A'),h.Fact('s1',S,'b','s','c','B'))))
        calls.clear();return w,calls
    if profile.startswith('canonical_lease_'):
        A=load('canonical_map_admission');w=ordinary();pp=pin(w);args=dict(owner=owner,generation=w.version,context=S,scope_version=w.scope_versions[S])
        z=A.issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=A.CanonicalAdmissionBudget())
        assert z.status=='issued' and z.lease is not None,z.reason
        lease=z.lease;work=A.lease_check_work(**args)
        assert A.check_canonical_map_lease(b,w,lease,budget=work,**args).ok
        assert not A.check_canonical_map_lease(b,w,lease,budget=work-1,**args).ok
        assert not A.check_canonical_map_lease(b,w,replace(lease),budget=work,**args).ok
        cold=track(h.Map.load(w.dump()));assert cold.version==w.version and cold is not w
        assert not A.check_canonical_map_lease(b,cold,lease,budget=work,**args).ok
        changed=track(w.revise(add=(h.Fact('foreign','other','a','r','b','Z'),)))
        assert not A.check_canonical_map_lease(b,changed,lease,budget=work,**args).ok
        bw,calls=badworld();bad=A.issue_canonical_map_lease(b,bw,owner=owner,generation=bw.version,limits=A.CanonicalAdmissionBudget())
        assert bad.status=='refused' and bad.lease is None and not calls
        small=A.issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=replace(A.CanonicalAdmissionBudget(),max_hash_bytes=0));assert small.lease is None
        flags(z);records.append(('explicit_canonical_owner_admission',z.status,z.cost.work_units,z.cost.hash_bytes,work,bad.reason,'cold/stale/copied/cap_refused'))
        if profile=='canonical_lease_issue_only':
            assert PKG+'.cognitive_menu' not in sys.modules
        else:
            C=load('cognitive_menu');i=C.ObservedConjunctiveIntent(pattern(w))
            r=A.dispatch_admitted_observed(b,w,lease,i,budget=cap);assert r.lease_verified and len(r.result.result.patterns)==1
            base=dispatch(w,i);assert base.result==r.result.result and r.charged==base.charged+2*work
            flags(r);records.append(('admitted_observed_wrapper',r.status,r.charged,base.charged,2*work))
    if profile=='fact_only_direct' or profile.startswith('fast_observed_sufficient_') or profile in ('observed_sufficient_direct','fast_visible_observed') or public:
        F=load('fact_dispatch');w=ordinary();pp=pin(w);issued=L.issue_law_catalog(b,w,(),pp)
        q=F.FactOnlyQuery('a','r','observed_fact_only')
        if profile=='fact_only_direct':
            r=F.read_fact_only(issued.catalog,w,pp,q);assert r.complete_observation_slot and len(r.observations)==2
            assert F.verify_fact_only(issued.catalog,w,pp,q,r).ok
            bw,calls=badworld();bp=pin(bw);bi=L.issue_law_catalog(b,bw,(),bp);z=F.read_fact_only(bi.catalog,bw,bp,q)
            assert z.status=='refused' and not z.observations and not calls
            flags(r);records.append(('fact_only_local_exact',r.status,r.work_units,z.status,z.reason))
        else:
            T=load('cognitive_types');Q=load('proofs').Query
            def call(w,pp,q,cat):
                i=T.ObservedSufficientTask(pp,(),Q('a','r'),T.OBSERVED_SUFFICIENT_OBJECTIVE) if profile!='fast_visible_observed' else T.ObservationIntent(pp,cat,q)
                if profile=='observed_sufficient_direct':return load('observed_sufficient').read_observed_sufficient(b,w,i,owner=owner,budget=cap,mode='slot')
                return dispatch(w,i) if public else load('fast_menu').dispatch(w,i,budget=cap,hkb_binding=b)
            r=call(w,pp,q,issued.catalog);flags(r)
            bw,calls=badworld();bp=pin(bw);bi=L.issue_law_catalog(b,bw,(),bp);z=call(bw,bp,q,bi.catalog)
            assert z.status in ('refused','unqualified') and 'nonexact_HKB_Fact_type' in z.reason and not calls,(profile,z.status,z.reason,calls)
            zr=getattr(z,'result',z);assert not getattr(zr,'values',()) and not getattr(zr,'observations',()) and not getattr(zr,'conditional_attempted',False)
            flags(z);records.append(('fast_guard_local_exact_component',r.status,z.status,z.reason,'no_global_owner_admission'))
            assert PKG+'.canonical_map_admission' not in sys.modules
    if profile=='observed_conjunctive_direct' or public:
        C=load('observed_conjunctive');w=ordinary();p=pattern(w);r=C.read_observed_patterns(b,w,p,budget=cap)
        assert len(r.patterns)==1;bw,calls=badworld();z=C.read_observed_patterns(b,bw,pattern(bw),budget=cap)
        assert z.status=='refused' and not z.current_edges and not z.patterns and not calls
        records.append(('direct_observed_exact_component',r.status,r.work_units,z.reason))
        assert PKG+'.canonical_map_admission' not in sys.modules
    if profile in ('observed_source_stability_direct','observed_source_resilience_direct') or public:
        w=ordinary();p=pattern(w);D=load('observed_distinct_sources');i=D.DistinctSourceIntent(p,('a','b','c'))
        if profile!='observed_source_resilience_direct':
            M=load('observed_source_stability');r=M.qualify_source_stability(b,w,i,budget=cap)
            assert r.qualified and r.stability_independently_verified and r.allocation.capacity==2 and len(r.occurrences)==2
            if public:
                pub=dispatch(w,load('cognitive_menu').ObservedSourceAllocationIntent(i,'stability','alternating'));assert pub.result==r
            flags(r);records.append(('source_stability_exact',r.status,r.allocation.capacity,len(r.occurrences),r.work_units))
        if profile!='observed_source_stability_direct':
            M=load('observed_source_resilience');r=M.qualify_source_resilience(b,w,i,budget=cap)
            assert r.qualified and r.resilience_independently_verified and (r.minimum_removals,r.guaranteed_safe_deletions)==(2,1)
            if public:
                pub=dispatch(w,load('cognitive_menu').ObservedSourceAllocationIntent(i,'resilience','subset_bitset'));assert pub.result==r
            flags(r);records.append(('source_resilience_exact',r.status,r.minimum_removals,r.guaranteed_safe_deletions,r.work_units))
    if profile in ('typed_voi_post_bound_direct','typed_voi_post_shared_direct'):
        P=load('typed_voi_post_bound');Q=load('proofs').Query
        qs=tuple('q'+str(j)for j in range(3));ent={'day':'flag','night':'flag','other':'flag'}
        ent.update({x:'node'for x in (*qs,'x','y','z','x0','x1','x2','y0','y1','y2')})
        roles=tuple(h.Role(r,'node','node',True)for r in ('a','b','h'))+(h.Role('mode','node','flag',True),)
        rows=[];srcs=[]
        for sc in ('fit1','fit2'):
            for j in range(5):
                src=f'{sc}/src{j}';srcs.append(src);rows.append(h.Fact(f'{sc}/f{j}',sc,'x','a','y',src))
        for j,g in enumerate(('day','night','day')):
            s=qs[j];mid=f'x{j}';target=f'y{j}';a,z=('a','b')if g=='day'else('b','a')
            rows.extend((h.Fact(f'g{j}',S,s,'mode',g,'guard'),h.Fact(f'a{j}',S,s,a,mid,'body'),h.Fact(f'b{j}',S,mid,z,target,'body')))
        rows.append(h.Fact('sentinel',S,'z','a','x','sentinel'));w=track(h.Map(ent,roles,tuple(rows)))
        fit=tuple((sc,w.scope_versions[sc])for sc in ('fit1','fit2'))
        ls=(h.Law('daylaw',('a','b'),'h',('mode','day'),tuple(sorted(srcs)),fit),h.Law('nightlaw',('b','a'),'h',('mode','night'),tuple(sorted(srcs)),fit));queries=tuple(Q(s,'h')for s in qs)
        args=dict(owner=owner,context=S,laws=ls,queries=queries);r=P.read_typed_post_bounded(b,w,budget=P.POST_WORK_RESERVE,**args)
        assert r.qualified and len(r.results)==3,r.reason;flags(r)
        for q,z in zip(queries,r.results,strict=True):
            pp,pc=L.caller_catalog_pin(b,w,ls,owner=owner,context=S);A=load('logical_orchestration');base=load('samecall_logical_reuse').orchestrate_reused(b,w,A.LogicalTask(pp,ls,q),budget=2048-pc)
            assert (z.primary,z.values,z.status)==(base.primary,base.values,base.status)
        if profile=='typed_voi_post_shared_direct':
            M=load('typed_voi_post_shared');z=M.read_typed_post_shared(b,w,budget=M.SHARED_POST_RESERVE,**args)
            assert z.qualified and len(z.results)==3 and r.work-z.work==3*(80+342)-342-12
            assert all((u.primary,u.values,u.status)==(v.primary,v.values,v.status)for u,v in zip(r.results,z.results,strict=True))
            assert not M.read_typed_post_shared(b,w,budget=M.SHARED_POST_RESERVE-1,**args).qualified
            flags(z);records.append(('typed_post_shared',r.work,z.work,z.cost.shared_declaration,z.cost.subject_checks))
        else:
            assert not P.read_typed_post_bounded(b,w,budget=P.POST_WORK_RESERVE-1,**args).qualified
            records.append(('typed_post_bound',r.work,r.cost.shape_guard,len(r.results)))
    if profile.startswith('transitive_') or public:
        Q=load('proofs').Query;R=load('recursive_reasoning');T=load('transitive_copy_scc')
        rb=R.RecursiveBudget(max_work_units=cap,max_values=2048,max_rank=128)
        def fixture(cone=False):
            names=('a','b','c','d');roles=('h0','h1','edge')+ (('l0','l1') if cone else ())
            w=track(h.Map({x:'T'for x in names},tuple(h.Role(x,'T','T',False)for x in roles),tuple(h.Fact(f'f{i}',S,u,'edge',v,f'group{i%2}')for i,(u,v)in enumerate(zip(names,names[1:])))))
            laws=(h.Law('copy0',('h1',),'h0'),h.Law('copy1',('h0',),'h1'),h.Law('binary',('h1','h1'),'h0'))
            laws+=((h.Law('import0',('l0',),'h1'),h.Law('import1',('l1',),'l0'),h.Law('lower-terminal',('edge',),'l1')) if cone else (h.Law('terminal',('edge',),'h1'),))
            q=Q('a','h0');return w,q,laws,pin(w,laws)
        cone=profile=='transitive_copy_cone_direct'
        w,q,laws,pp=fixture(cone);a=(load('transitive_copy_cone').certified_transitive_copy_cone_read if cone else T.certified_transitive_scc_read)(b,w,pp,q,laws,total_work_units=cap,budget=rb)
        assert a.complete,a.reason
        values=a.result.compact.values if cone else a.result.values
        assert {v.object for v in values}=={'b','c','d'}
        flags(a);records.append(('transitive_current',profile,a.work,tuple(v.object for v in values)))
        if cone:
            M=load('transitive_copy_cone');assert a.result.root_relation_only and not a.result.lower_roles_equal_root_claimed
            assert M.verify_transitive_copy_cone(b,w,laws,a.result,pin=pp,query=q,budget=rb).ok
            e=M.expand_copy_cone_witness(a.result,'d',total_work_units=cap,budget=rb)
            assert M.verify_expanded_copy_cone_witness(b,w,laws,a.result,e,pin=pp,query=q,budget=rb).ok
            flags(a.result);records.append(('copy_cone_root_only',a.result.root_copy_scc,a.result.lower_roles,e.work))
        elif profile=='transitive_shared_witness_direct':
            M=load('transitive_shared_witness');z=M.certified_shared_transitive_witness(b,w,pp,q,laws,targets=('b','d'),total_work_units=cap,method='interned_balanced',budget=rb)
            assert z.complete,z.reason
            assert M.verify_shared_transitive_witness(b,w,laws,z.closure,z.witness,pin=pp,query=q,targets=('b','d'),budget=rb).ok
            flags(z);records.append(('transitive_shared_witness',z.work,len(z.witness.nodes)))
        elif profile in ('transitive_outline_verbose_direct','transitive_outline_compact_direct'):
            cue=load('goa_native').cue_bytes((1.,-0.)+(0.,)*62);kw=dict(expected_world=w,selected_object='d',input64=cue,total_work_units=cap,budget=rb)
            if profile.endswith('verbose_direct'):
                M=load('transitive_witness_outline');z=M.build_transitive_outline(b,w,pp,q,laws,a.result,**kw);v=M.verify_transitive_outline(b,w,pp,q,laws,a.result,z.outline,**kw)
                assert PKG+'.compact_transitive_outline' not in sys.modules
                semantic=z.outline.seal
            else:
                M=load('compact_transitive_outline');z=M.build_compact_outline(b,w,pp,q,laws,a.result,**kw);v=M.verify_compact_outline(b,w,pp,q,laws,a.result,z.outline,**kw)
                d=M.decode_compact_outline(z.outline.wire,total_work_units=cap);assert d.ok
                semantic=sha(json.dumps(d.semantic_payload,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            assert z.outline is not None and v.ok,(z.reason,v.reason);flags(z.outline)
            records.append(('selected_nonexecuting_outline',z.outline.sealed_payload_bytes,z.work,v.work,semantic))
        if public:
            C=load('cognitive_menu')
            x=dispatch(w,C.RecursiveIntent(pp,laws,q,'transitive_copy_scc'));assert x.result.complete and x.result.result==a.result
            w,q,laws,pp=fixture(True)
            x=dispatch(w,C.RecursiveIntent(pp,laws,q,'transitive_copy_cone'));assert x.result.complete and x.result.result.root_relation_only
            flags(x);records.append(('public_explicit_scc_cone',x.charged,'no_native'))
    if profile in ('episodic_count_direct','projected_count_router_direct'):
        w=ordinary();p=pattern(w)
        if profile=='episodic_count_direct':
            M=load('episodic_count');i=M.CutsetIntent(p,('y',),('x','z'));z=M.read_episodic_count(b,w,i,budget=cap,policy='online',partition_variable='y')
        else:
            M=load('projected_count_router');i=M.CutsetIntent(p,('y',),('x','z'));z=M.read_projected_count(b,w,i,budget=cap,method='condition_bucket')
        r=z.result if profile=='projected_count_router_direct'else z
        n=r.pattern_count if profile=='projected_count_router_direct'else r.count
        assert r.count_independently_verified and n==1,(r.status,r.reason)
        flags(r);records.append(('exact_optional_count',r.status,n,z.work_units))
    for w,prior in worlds:assert w.version==prior
    assert not any(n.startswith(('ziwago','torch','numpy'))for n in sys.modules)
    return records

def child(repo,profile,root,inventory_path,reference,manifest,orange,g94manifest):
    inv=json.loads(Path(inventory_path).read_text());p=inv['profiles'][profile];start=time.perf_counter()
    if profile in NEW:out=dict(profile=profile,ok=True,receipts=new_checks(profile,root,inv,reference))
    else:
        out=older.child(repo,profile,root,inventory_path,reference,manifest,orange,g94manifest)
        if profile in GUARD:out['receipts']+=new_checks(profile,root,inv,reference)
    loaded=[]
    for name,module in tuple(sys.modules.items()):
        if name==PKG or name.startswith(PKG+'.'):
            file=Path(module.__file__).resolve();assert file.is_relative_to(Path(root).resolve()),(name,file)
            short='__init__'if name==PKG else name[len(PKG)+1:];assert short in p['modules'],(name,short);loaded.append(short)
    out.update(loaded=sorted(loaded),unloaded=sorted(set(p['modules'])-set(loaded)),child_seconds=time.perf_counter()-start)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--inventory',required=True);p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--orange',required=True);p.add_argument('--g94-manifest',required=True);p.add_argument('--dependency-path',action='append',default=[]);p.add_argument('--output',required=True);p.add_argument('--profile',action='append');a=p.parse_args()
    inv=json.loads(Path(a.inventory).read_text());records=[]
    for name,profile in inv['profiles'].items():
        if a.profile and name not in a.profile:continue
        with tempfile.TemporaryDirectory(prefix='goa-gy39-profile-')as tmp:
            root=Path(tmp);pkg=root/PREFIX;pkg.mkdir(parents=True)
            for m in profile['modules']:
                raw=source_bytes(a.repo,inv,inv['sources'][m]);(pkg/(m+'.py')).write_bytes(raw)
            if name in ('frozen_shadow_guard_direct','frozen_filtered_portable_direct','typed_voi_advisory_direct'):
                raw=source_bytes(a.repo,inv,inv['frozen_policy']);(pkg/'U16_FROZEN_SWITCH_POLICY.json').write_bytes(raw)
            cmd=[sys.executable,'-I',str(Path(__file__).resolve()),'--child',a.repo,name,tmp,a.inventory,a.reference,a.manifest,a.orange,a.g94_manifest]
            if name in ('g94_external_diagnostic_source','fixture_law_external_issuer'):cmd+=a.dependency_path
            proc=subprocess.run(cmd,capture_output=True,text=True)
            if proc.returncode:records.append(dict(profile=name,ok=False,error=proc.stderr[-5000:],stdout=proc.stdout[-1000:]))
            else:records.append(json.loads(proc.stdout))
        print(name,records[-1]['ok'],len(records[-1].get('loaded',[])),flush=True)
    Path(a.output).write_text(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        for d in sys.argv[10:]:sys.path.append(d)
        print(json.dumps(child(*sys.argv[2:10]),ensure_ascii=False))
    else:main()
