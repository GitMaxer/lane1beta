"""Public dispatcher differential against actual module results and literal oracles."""
import argparse,json,math,random,sys,traceback,os
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
from collections import defaultdict,Counter
from itertools import combinations
from strict_fast_parity import canon
HERE=Path(__file__).parent
SNAP=Path(os.environ.get('GOA_DISPATCH_STRESS_SNAPSHOT',str(HERE/'dispatch_stress_base')))
sys.path.insert(0,str(SNAP))
from goa_yellow import cognitive_menu as M,fast_menu as F
from goa_yellow.hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from goa_yellow.benchmark_proofs_hkb import load_core
from goa_yellow.law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from goa_yellow.proofs import Query
from goa_yellow.path_read import read_path
from goa_yellow.qualified_fact_read import read_qualified_fact
from goa_yellow.fact_dispatch import FactOnlyQuery
from goa_yellow.context_comparison import read_context_comparison,ScopeRoleConstraint,ScopeReadSpec
from goa_yellow.context_comparison_groups import read_context_comparison_groups,read_context_requested_pairs,ContextPairRequest
from goa_yellow.test_context_comparison import fixture as context_fixture,oracle_slot,oracle_pair
from goa_yellow.benchmark_logical_alternatives import make as alternative_fixture
from goa_yellow.logical_alternatives import read_logical_alternatives,LogicalAlternativeTask
from goa_yellow.shared_logical_alternatives import read_shared_logical_alternatives
from goa_yellow.nested_source_cuts import minimal_source_cuts,CutBudget,verify_minimal_cuts
from goa_yellow.recursive_source_cuts import recursive_source_cuts,verify_recursive_source_cuts
from goa_yellow.hypothesis_refinement import refine,RefinementBudget
from goa_yellow.extraction import NavigationSeed
from goa_yellow.logical_orchestration import LogicalTask,orchestrate
from goa_yellow.samecall_logical_reuse import orchestrate_reused
SEEDS=tuple(range(373101,373107));CAPS=(0,1,16,64,256,1024,4096,16384,65536,262144);TAMPER=(0,64,65536)
CB=CatalogBudget();S='scope';OWNER='dispatcher-stress'
FLAGS=('identity_verified','identity_inferred','cross_scope_truth','temporal_order_inferred','source_authority','hkb_support_qualified','execution_permitted','write_permitted','hkb_write_permitted')
def check_flags(x):
    for k in FLAGS:
        if hasattr(x,k):assert not getattr(x,k),(type(x).__name__,k)
def errsig(e):return (type(e).__name__,str(e))
def frozen_world(w):return (w.version,w.facts,w.roles,tuple(w.scope_versions.items()))
def hints(owner,gen,cap):
    # Caller resource caps independently normalized, not used as evidence.
    return (('full',None,cap),('half',M.ResourceHint(owner,gen,128,64),cap*128*192//65536),('zero',M.ResourceHint(owner,gen,0,0),0))
class Audit:
    def __init__(self):self.stats=defaultdict(Counter);self.errors=[];self.examples=[];self.digest=sha256()
    def record(self,fam,tag,w,intent,b,cap,nav,direct,validate=None,hint=None,effective=None,gate=None,fast=False):
        z=self.stats[fam];z['attempts']+=1;before=frozen_world(w)
        if effective is None:effective=cap
        try:
            def call(fn):
                try:return fn(),None
                except (ValueError,TypeError,KeyError,AttributeError) as e:return None,errsig(e)
            r,e=call(lambda:M.dispatch(w,intent,budget=cap,hkb_binding=b,navigation=nav,resources=hint))
            self.digest.update(json.dumps((fam,str(tag),cap,e if e is not None else canon(r)),ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()+b'\n')
            if fast:
                t,ef=call(lambda:F.dispatch(w,intent,budget=cap,hkb_binding=b,navigation=nav,resources=hint));assert e==ef and (e is not None or r==t),('fast_mismatch',e,ef)
                z['fast_exact_parity']+=1
            if gate:
                assert e is None and r.status=='refused' and r.reason==gate and r.charged==0 and r.result is None,(gate,e,r)
                z['wrapper_gate_refused']+=1;z['refused']+=1;assert frozen_world(w)==before;return r
            d,de=call(lambda:direct(effective))
            if e is not None or de is not None:
                assert e==de,('exception_mismatch',e,de)
                # KeyError/AttributeError are not intentional public contract
                # errors; retain as distinct issues even when both share it.
                if e[0] in ('KeyError','AttributeError'):raise AssertionError(('unexpected_internal_exception',e))
                z['matching_explicit_exception']+=1;assert frozen_world(w)==before;return None
            assert 0<=r.charged<=effective<=cap and r.effective_budget==effective,('cap',r.charged,effective,cap,r.effective_budget)
            assert r.result==d,('direct_result_mismatch',r.status,type(d).__name__)
            actual=getattr(d,'work_units',getattr(d,'work',getattr(getattr(d,'cost',None),'visible_units',None)))
            assert actual is not None and r.charged==actual,('charge',r.charged,actual)
            assert r.execution_permitted is False;check_flags(d)
            z['direct_exact_parity']+=1;z['work']+=r.charged;z['status:'+str(r.status)]+=1
            if r.status.startswith('refus') or r.status in ('unqualified','stale','unknown_target','missing_hkb_binding'):z['refused']+=1
            if validate:validate(d,z)
            assert frozen_world(w)==before,'Map mutated'
            return r
        except Exception as x:
            self.errors.append({'family':fam,'tag':str(tag),'cap':cap,'effective':effective,'error':str(x)[:1000],'trace':traceback.format_exc(limit=5)})
            return None
def cut_sets(fp,k):
    if not fp or any(not f for f in fp):return set()
    uni=sorted(set.union(*(set(f) for f in fp)));out=set()
    for n in range(1,min(k,len(uni))+1):
        for x in combinations(uni,n):
            v=frozenset(x)
            if all(v&f for f in fp) and not any(g<v for g in out):out.add(v)
    return out
def literal_footprints(w,q,laws,target,scope,excluded=(),protected=(),head_group=None,pairwise=False):
    """Independent literal finite source-set fixed point; small fixtures only.
    All actual Map facts in current scope, no GOA demand/antichain/rank state.
    Exact target observed row cannot seed its own conditional derivation.
    """
    table=defaultdict(set);obs=defaultdict(list);ex=set(excluded)
    for r in w.facts:
        if r.scope!=scope:continue
        obs[r.subject,r.role].append(r)
        if r.source not in ex and (r.subject,r.role,r.obj)!=(q.subject,q.predicate,target):table[r.subject,r.role].add((r.obj,frozenset((r.source,)),frozenset(),False))
    for _ in range(128):
        additions=defaultdict(set)
        for l in laws:
            f0=frozenset(l.sources)
            if f0&ex:continue
            for a,k in w.entities.items():
                if k!=w.schema[l.head].domain:continue
                if l.guard:
                    gp,gv=l.guard;front={(a,frozenset((r.source,)),f0) for r in obs[a,gp] if r.obj==gv and r.source not in ex|f0}
                else:front={(a,frozenset(),f0)}
                for p in l.path:
                    nxt=set()
                    for obj,ls,fs in front:
                        for target2,u,v,_ in table[obj,p]:
                            if (pairwise and ls&u) or (ls|u)&(fs|v):continue
                            nxt.add((target2,ls|u,fs|v))
                    front=nxt
                additions[a,l.head].update((o,l,f,True) for o,l,f in front)
        changed=False
        for key,rs in additions.items():
            n=len(table[key]);table[key].update(rs);changed|=len(table[key])!=n
        if not changed:break
        assert sum(map(len,table.values()))<=50000,'literal source oracle cap'
    else:raise AssertionError('literal source oracle rounds')
    fp=set()
    for row in obs[q.subject,q.predicate]:
        if row.obj!=target or row.source in ex or (head_group is not None and row.source!=head_group):continue
        for obj,l,f,cond in table[q.subject,q.predicate]:
            if cond and obj==target and row.source not in l|f:fp.add(frozenset((l|f|{row.source})-set(protected)))
    return {f for f in fp if not any(g<f for g in fp)}
def validate_cut(rr,z,*,fp,k,recursive=False,blocked=False):
    if not rr.complete:
        assert not rr.cuts and not rr.footprints and not getattr(rr,'counterexample_footprints',()),'partial cuts leaked'
        z['incomplete']+=1;return
    assert not blocked,'invalid current source base qualified'
    z['qualified']+=1;check_flags(rr)
    if recursive:
        if rr.footprint_family_complete:assert set(map(frozenset,rr.footprints))==fp
        if rr.method=='implicit':assert not rr.footprints and not rr.footprint_family_complete
        assert all(any(e<=frozenset(x) for e in fp) for x in rr.counterexample_footprints)
    elif rr.method=='symbolic':assert set(map(frozenset,rr.footprints))==fp
    else:assert not rr.footprints # exhaustive certifies cuts, not footprint family
    assert {frozenset(x.groups) for x in rr.cuts}==cut_sets(fp,k),('literal_cut_set',rr.cuts,fp)
    z['literal_cut_oracle']+=1
def validate_context(w,t,r,z):
    check_flags(r);specs={s.context:s for s in t.scopes};by={}
    for x in r.slots:
        key=(x.context,x.subject,x.constraint);assert key not in by;by[key]=x
        assert x.context in specs and x.subject in t.subjects and x.constraint in specs[x.context].constraints
        truth=oracle_slot(w,specs[x.context],x.subject,x.constraint)
        if x.qualified or x.status!='slot_unqualified':assert x==truth,(x,truth)
        else:assert not x.values and not x.current_edges
        z['literal_slot']+=int(x.qualified);z['unqualified_slot']+=int(not x.qualified)
    if r.complete_all_slots:
        assert r.final_owner_pin_verified and r.all_requested_scope_pins_current and all(x.qualified for x in r.slots)
        assert len(by)==len(t.subjects)*sum(len(s.constraints) for s in t.scopes)
        z['qualified']+=1
    else:z['incomplete']+=1
    if hasattr(r,'comparisons'):
        for c in r.comparisons:
            req=[x for x in c.entries if x.status!='not_requested']
            for x in req:assert x==by[x.context,c.subject,c.constraint]
            assert c.pairs==tuple(oracle_pair(a,b) for j,a in enumerate(req) for b in req[j+1:])
            z['literal_pairs']+=len(c.pairs)
    else:
        if r.groups_independently_verified:
            keys={(x.subject,x.constraint) for x in r.slots};assert keys=={(g.subject,g.constraint) for g in r.groups}
            for g in r.groups:
                members={}
                for c in g.classes:
                    for context in c.contexts:
                        assert context not in members;members[context]=c
                assert set(members)==set(g.requested_contexts)
                for context,c in members.items():
                    x=by[context,g.subject,g.constraint]
                    assert (c.status,c.qualified,c.scope_current,c.values,c.selected_source_groups,c.current_source_groups)==(x.status,x.qualified,x.scope_current,x.values,x.selected_source_groups,x.current_source_groups)
                z['literal_groups']+=1
        else:assert not r.groups
        if not r.expansion_complete:assert not r.expanded_blocks
        for b in r.expanded_blocks:
            for p in b.pairs:assert p==oracle_pair(by[p.left_context,b.subject,b.constraint],by[p.right_context,b.subject,b.constraint]);z['literal_pairs']+=1
def context_panel(a,b,h,seed):
    kind=('heterogeneous','unequal','source_only','missing_conflict','agreement','different')[seed%6]
    w,t=context_fixture(h,seed,2+seed%3,2+seed%3,3+seed%3,kind)
    c=t.scopes[0].constraints[0];other=next((x for x in t.scopes[1:] if c in x.constraints),None)
    requests=() if other is None else (ContextPairRequest(t.subjects[0],c,other.context,t.scopes[0].context),)
    variants=[('full_pairs',None,False),('groups',None,False),('groups',None,True),('requested_pairs',requests,False)]
    for mode,prs,expand in variants:
        method=('scope_union','scope_union_reserved','role_batch','per_slot')[seed%4]
        i=M.ContextReadIntent(t,mode=mode,method=method,pair_requests=prs,expand_all=expand)
        def direct(cap,ww=w,tt=t,ii=i,bb=b):
            if ii.mode=='full_pairs':return read_context_comparison(bb,ww,tt,budget=cap,method=ii.method,limits=ii.limits)
            op=read_context_comparison_groups if ii.mode=='groups' else read_context_requested_pairs
            return op(bb,ww,tt,budget=cap,method=ii.method,limits=ii.limits,pair_requests=ii.pair_requests,expand_all=ii.expand_all)
        for cap in CAPS[:-1]:
            for tag,hint,eff in hints(t.owner,t.generation,cap):
                a.record('context_'+mode,(seed,kind,mode,expand,tag),w,i,b,cap,None,direct,lambda r,z:validate_context(w,t,r,z),hint,eff)
        # Source-only revision, generation refreshed but prior scope pin
        # retained. Other independently current scopes may still qualify.
        f=next(x for x in w.facts if x.scope==t.scopes[0].context);nw=w.revise(retract=(f.key,),add=(replace(f,source='new_source'),));nt=replace(t,generation=nw.version);ni=replace(i,task=nt)
        for cap in TAMPER:
            a.record('context_'+mode,(seed,'stale_map'),nw,i,b,cap,None,None,gate='stale_generation')
            a.record('context_'+mode,(seed,'stale_scope'),nw,ni,b,cap,None,lambda c:direct(c,nw,nt,ni),lambda r,z:validate_context(nw,nt,r,z))
            a.record('context_'+mode,(seed,'foreign_binding'),w,i,replace(b),cap,None,lambda c:direct(c,bb=replace(b)),lambda r,z:validate_context(w,t,r,z))
            a.record('context_'+mode,(seed,'invalid_resource'),w,i,b,cap,None,None,hint=M.ResourceHint('foreign',t.generation,256,0),gate='invalid_resource_hint')
def validate_alts(w,t,r,z,rank,expected,invariant,blocked=False):
    check_flags(r)
    if r.selected_batch_complete:assert tuple((x.subject,x.zone,x.score) for x in r.alternatives)==rank
    if r.every_candidate_qualified:assert r.selected_batch_complete and all(x.logical_read is not None for x in r.alternatives);z['qualified']+=1
    else:z['incomplete']+=1
    if blocked:assert not r.every_candidate_qualified and not r.invariant_conditional_values
    for x in r.alternatives:
        check_flags(x)
        if x.logical_read is not None:
            assert not blocked and x.logical_read.primary_qualified and (x.status,x.values)==expected[x.subject]
            z['literal_candidate']+=1
        else:assert not x.values
        assert tuple((e.id,e.source,e.context) for e in x.head_observations)==tuple((f.key,f.source,f.scope) for f in w.lookup(t.pin.context,x.subject,t.navigation.request.roles[0]))
    if r.invariant_conditional_values:assert r.every_candidate_qualified and r.selected_batch_complete and r.invariant_conditional_values==invariant
def alt_panel(a,b,h,seed):
    fams=('direct_unknown','flat_union','nested','recursive','recursive_unknown','conflict')
    for f in fams:
        w,t,n,pc,rank,expected,invariant=alternative_fixture(b,h,seed,f,2+seed%3)
        for pol in ('sequential','shared_sequential'):
            op=read_shared_logical_alternatives if pol.startswith('shared') else read_logical_alternatives
            i=M.LogicalAlternativesIntent(t,policy=pol)
            for cap in CAPS[:-1]:
                for tag,hint,eff in hints(t.pin.owner,t.pin.generation,cap):
                    a.record('alt_'+pol,(seed,f,tag),w,i,b,cap,n,lambda c:op(b,w,t,n,budget=c,policy=pol),lambda r,z:validate_alts(w,t,r,z,rank,expected,invariant),hint,eff)
            if f not in ('flat_union','conflict'):continue
            # Explicit current caller inputs: not a producer tamper.
            variants=[('foreign_nav_owner',t,replace(n,owner='foreign')),
                      ('foreign_nav_context',t,replace(n,context='OTHER')),
                      ('foreign_nav_generation',t,replace(n,generation='stale')),
                      ('unknown_active',t,replace(n,candidates=n.candidates+(NavigationSeed('missing',0,t.navigation.request.cue),))),
                      ('nan_active',t,replace(n,candidates=n.candidates+(NavigationSeed(n.candidates[0].subject,0,(float('nan'),)+t.navigation.request.cue[1:]),))),
                      ('truncated_candidate',replace(t,navigation=replace(t.navigation,max_seeds=1)),n),
                      ('wrong_catalog',replace(t,pin=replace(t.pin,catalog_digest='wrong')),n)]
            if t.laws:variants.append(('omitted_law',replace(t,laws=t.laws[:-1]),n))
            for tag,tt,nn in variants:
                ii=M.LogicalAlternativesIntent(tt,policy=pol)
                for cap in TAMPER:
                    a.record('alt_'+pol,(seed,f,tag),w,ii,b,cap,nn,lambda c:op(b,w,tt,nn,budget=c,policy=pol),lambda r,z:validate_alts(w,tt,r,z,rank,expected,invariant,True))
            change=next(f for f in w.facts if f.scope==t.pin.context);nw=w.revise(retract=(change.key,),add=(replace(change,source='new_source'),))
            nt=replace(t,pin=replace(t.pin,generation=nw.version),navigation=replace(t.navigation,request=replace(t.navigation.request,generation=nw.version)));nn=replace(n,generation=nw.version)
            for cap in TAMPER:
                a.record('alt_'+pol,(seed,f,'stale_map'),nw,i,b,cap,n,None,gate='stale_generation')
                a.record('alt_'+pol,(seed,f,'stale_scope'),nw,M.LogicalAlternativesIntent(nt,policy=pol),b,cap,nn,lambda c:op(b,nw,nt,nn,budget=c,policy=pol),lambda r,z:validate_alts(nw,nt,r,z,rank,expected,invariant,True))
                a.record('alt_'+pol,(seed,f,'forged_binding'),w,i,replace(b),cap,n,lambda c:op(replace(b),w,t,n,budget=c,policy=pol),lambda r,z:validate_alts(w,t,r,z,rank,expected,invariant,True))
def source_fixture(h,seed,recursive,regime):
    rng=random.Random(seed);n=3+seed%2;names=[f'a{i}' for i in range(n)];types={k:'T' for k in (*names,'z','yes','no')}
    roles=(h.Role('h','T','T',False),h.Role('step','T','T',False),h.Role('p','T','T',True),h.Role('q','T','T',True),h.Role('edge','T','T',False),h.Role('g','T','T',True))
    root=names[0];target=names[-1] if recursive else 'z';rows=[]
    if regime!='missing_head':rows.extend(((root,'h',target,'head0'),(root,'h',target,'head1')))
    if recursive:
        for i in range(n-1):
            rows.append((names[i],'edge',names[i+1],f'e{i}'))
            if seed%2:rows.append((names[i],'edge',names[i+1],'common'))
        if seed%3==0:rows.append((names[-1],'edge',names[0],'cycle'))
        laws=(h.Law('fold',('step',),'h'),h.Law('advance',('edge','h'),'step',guard=('g','yes') if regime=='guard' else None),h.Law('ground',('edge',),'h'))
        if regime in ('guard','conflict'):
            for s in names:rows.append((s,'g','yes','guard'))
            if regime=='conflict':
                # Functional guard conflict is reachable and cannot be masked
                # by source exclusion. Use guarded actual law.
                rows.append((root,'g','no','conflict'));laws=(laws[0],replace(laws[1],guard=('g','yes')),laws[2])
    else:
        rows.extend(((root,'p',names[1],'p0'),(root,'p',names[1],'common'),(names[1],'q',target,'q0'),(names[1],'q',target,'q1')))
        if regime=='guard':rows.append((root,'g','yes','guard'))
        if regime=='conflict':rows.append((root,'p',names[-1],'conflict'))
        laws=(h.Law('inner',('p','q'),'step',guard=('g','yes') if regime=='guard' else None),h.Law('outer',('step',),'h'))
    if regime=='empty':
        rows=[x for x in rows if x[1]=='h']
        if not rows:rows=[(root,'g','yes','anchor')]
    if seed%2:laws=tuple(replace(l,sources=('fit',)) for l in laws)
    w=h.Map(types,roles,tuple(h.Fact(f'f{i}',S,*x) for i,x in enumerate(rows)));return w,Query(root,'h'),laws,target
def source_panel(a,b,h,seed):
    for recursive in (False,True):
        for regime in ('normal','guard','conflict','missing_head','empty'):
            w,q,laws,target=source_fixture(h,seed,recursive,regime);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);cat=issue_law_catalog(b,w,laws,pin).catalog
            excluded=('common',) if seed%3==0 else ();protected=('head0',) if seed%4==0 else ();head='head1' if seed%5==0 else None;pair=seed%2==0;k=2
            fp=literal_footprints(w,q,laws,target,S,excluded,protected,head,pair) if regime!='conflict' else set()
            methods=('symbolic','implicit') if recursive else ('symbolic','exhaustive')
            for method in methods:
                if recursive:i=M.RecursiveSourceCutsIntent(pin,laws,q,target,excluded,protected,head,pair,limits=CutBudget(max_cut_size=k),method=method,linear_mode='auto' if seed%2 else 'none')
                else:i=M.SourceCutsIntent(pin,cat,laws,q,target,excluded,protected,head,pair,limits=CutBudget(max_cut_size=k),method=method)
                def direct(cap,ww=w,ii=i,bb=b):
                    if recursive:return recursive_source_cuts(bb,ww,ii.pin,ii.query,ii.laws,target=ii.target,total_work_units=cap,source_budget=ii.source_limits,cut_budget=ii.limits,caller_exclusions=ii.exclusions,protected_groups=ii.protected_groups,head_group=ii.head_group,pairwise=ii.pairwise,method=ii.method,linear_mode=ii.linear_mode)
                    return minimal_source_cuts(ww,ii.query,target=ii.target,binding=bb,catalog=ii.catalog,pin=ii.pin,laws=ii.laws,total_work_units=cap,cut_budget=ii.limits,caller_exclusions=ii.exclusions,protected_groups=ii.protected_groups,head_group=ii.head_group,pairwise_distinct_leaves=ii.pairwise_distinct_leaves,method=ii.method)
                family='recursive_cuts' if recursive else 'nested_cuts'
                for cap in (0,1,64,256,1024,4096,16384,65536,262144):
                    choices=hints(OWNER,w.version,cap) if cap in (0,1024,65536) else (('full',None,cap),)
                    for tag,hint,eff in choices:
                        rr=a.record(family,(seed,regime,method,tag),w,i,b,cap,None,direct,lambda r,z:validate_cut(r,z,fp=fp,k=k,recursive=recursive,blocked=regime in ('conflict','missing_head')),hint,eff)
                if regime!='normal':continue
                for tag,ii in [('wrong_digest',replace(i,pin=replace(pin,catalog_digest='bad'))),('omitted_law',replace(i,laws=laws[:-1])),('invalid_exclusions',replace(i,exclusions=('same','same')))]:
                    for cap in TAMPER:
                        a.record(family,(seed,method,tag),w,ii,b,cap,None,lambda c:direct(c,ii=ii),lambda r,z:validate_cut(r,z,fp=set(),k=k,recursive=recursive,blocked=True))
                f=w.facts[0];nw=w.revise(retract=(f.key,),add=(replace(f,source='new_source'),));np=replace(pin,generation=nw.version);ni=replace(i,pin=np)
                for cap in TAMPER:
                    a.record(family,(seed,method,'stale_map'),nw,i,b,cap,None,None,gate='stale_generation')
                    a.record(family,(seed,method,'stale_scope'),nw,ni,b,cap,None,lambda c:direct(c,nw,ni),lambda r,z:validate_cut(r,z,fp=set(),k=k,recursive=recursive,blocked=True))
                    a.record(family,(seed,method,'foreign_binding'),w,i,replace(b),cap,None,lambda c:direct(c,bb=replace(b)),lambda r,z:validate_cut(r,z,fp=set(),k=k,recursive=recursive,blocked=True))
                # Independent receipt replay rejects missing cut on complete
                # positive current source fixture; no externally reused receipt.
                r=direct(262144)
                if r.complete and r.cuts:
                    bad=replace(r,cuts=r.cuts[:-1]);kw=dict(total_work_units=524288,cut_budget=i.limits)
                    if recursive:v=verify_recursive_source_cuts(b,w,pin,q,laws,bad,source_budget=i.source_limits,**kw)
                    else:v=verify_minimal_cuts(w,q,bad,binding=b,catalog=cat,pin=pin,laws=laws,**kw)
                    assert not v.ok;a.stats[family]['omitted_cut_rejected']+=1

def validate_observation(w,q,scope,laws,r,z):
    check_flags(r)
    if r.verification is not None and r.verification.ok:
        rows=w.lookup(scope,q.subject,q.predicate);assert tuple((e.id,e.object,e.source,e.context) for e in r.observations)==tuple((x.key,x.obj,x.source,x.scope) for x in rows)
        assert tuple(sorted(r.competing_law_keys))==tuple(sorted(l.key for l in laws if l.head==q.predicate))
        role=w.schema[q.predicate];status='conflict' if role.functional and len({x.obj for x in rows})>1 else 'observed' if rows else 'missing'
        assert r.status=='observed_slot_'+status
        assert not r.logical_conclusion_qualified and not r.laws_evaluated
        z['qualified']+=1;z['literal_slot']+=1
    else:assert not r.observations and not r.competing_law_keys;z['incomplete']+=1

def validate_path(w,q,scope,r,z):
    check_flags(r)
    if r.result is None:z['incomplete']+=1;return
    rows=w.lookup(scope,q.subject,q.predicate);objs={f.obj for f in rows};role=w.schema[q.predicate];a=r.result
    if a.status=='fact':
        assert a.complete and not(role.functional and len(objs)>1)
        vals=tuple(sorted(x for x in objs if q.object is None or x==q.object))
        assert tuple(w.object for w in a.witnesses)==vals
        for w0 in a.witnesses:
            hop=w0.hops[0];assert tuple((x.id,x.source) for x in hop.receipts)==tuple((f.key,f.source) for f in rows if f.obj==w0.object)
        z['qualified']+=1;z['literal_slot']+=1
    elif a.status=='refused':z['qualified']+=1
    elif a.status=='unknown' and a.complete:z['qualified']+=1
    else:z['incomplete']+=1

def fast_panel(a,b,h,seed):
    for regime in ('normal','conflict','empty'):
        w,q,laws,target=source_fixture(h,seed,False,regime);q=Query(q.subject,'p')
        # Lawless strict path and explicit observation only are separate
        # contracts. Compare actual current result to each own literal slot.
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);cat=issue_law_catalog(b,w,laws,pin).catalog
        for audit in (False,True):
            i=M.RelationIntent(OWNER,w.version,S,q,(),audit)
            for cap in CAPS[:-1]:
                for tag,hint,eff in hints(OWNER,w.version,cap):
                    a.record('fast_strict',(seed,regime,audit,tag),w,i,b,cap,None,lambda c:read_path(w,owner=OWNER,context=S,query=q,laws=(),budget=c,audit_laws=audit,independent_plan=True),lambda r,z:validate_path(w,q,S,r,z),hint,eff,fast=True)
        for raw in (False,True):
            fq=FactOnlyQuery(q.subject,q.predicate,'observed_fact_only');i=M.ObservationIntent(pin,cat,fq,raw,laws if raw else None)
            for cap in CAPS[:-1]:
                for tag,hint,eff in hints(OWNER,w.version,cap):
                    a.record('fast_observation',(seed,regime,raw,tag),w,i,b,cap,None,lambda c:read_qualified_fact(w,fq,catalog=cat,pin=pin,total_work_units=c,binding=b,laws=i.laws,raw_audit=raw),lambda r,z:validate_observation(w,fq,S,laws,r,z),hint,eff,fast=True)
            a.record('fast_observation',(seed,'foreign_resource'),w,i,b,65536,None,None,hint=M.ResourceHint('foreign',w.version,256,0),gate='invalid_resource_hint',fast=True)
        # Exact upstream HKB-visible Answer, distinct from observation/union.
        law=h.Law('actual_flat',('p','q'),'h');hq=Query(q.subject,'h');i=M.RelationIntent(OWNER,w.version,S,hq,(law,),True,'hkb_visible');oracle=h.read(w,(law,),S,q.subject,budget=128)
        def valid_visible(r,z):
            if r.answer is not None:assert r.answer==oracle;z['qualified']+=1;z['actual_upstream_answer']+=1
            else:z['incomplete']+=1
        for cap in CAPS[:-1]:
            for tag,hint,eff in hints(OWNER,w.version,cap):
                a.record('fast_visible',(seed,regime,tag),w,i,b,cap,None,lambda c:direct_hkb_read(b,w,(law,),S,q.subject,DirectBudget(max_visible_units=c),owner=OWNER,generation=w.version,expected_scope_version=w.scope_versions[S]),valid_visible,hint,eff,fast=True)
        a.record('fast_visible',(seed,'missing_binding'),w,i,None,65536,None,None,gate='missing_or_mismatched_upstream_binding',fast=True)
        a.record('fast_visible',(seed,'forged_binding'),w,i,replace(b),65536,None,None,gate='invalid_upstream_binding',fast=True)
        a.record('fast_visible',(seed,'stale_generation'),w,replace(i,generation='stale'),b,65536,None,None,gate='stale_generation',fast=True)
def refinement_panel(a,b,h,seed):
    for regime in ('normal','conflict','empty'):
        w,q,laws,target=source_fixture(h,seed,False,regime)
        # Actual competing flat hypotheses; exact direct HKB Answer oracle,
        # not broader complete logical closure.
        laws=(h.Law('first',('p','q'),'h'),h.Law('other',('edge',),'h'))
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);cat=issue_law_catalog(b,w,laws,pin).catalog;sel=cat.select(w,pin,q.predicate)
        i=M.HypothesisRefinementIntent(pin,laws,sel,q)
        oracle=h.read(w,laws,S,q.subject,budget=256)
        def direct(cap,ii=i,ww=w,bb=b):return refine(bb,ww,ii.laws,ii.pin,ii.selection,ii.query,budget=replace(ii.limits,max_work_units=min(cap,ii.limits.max_work_units)),method=ii.method,prior=ii.prior)
        def val(r,z,blocked=False):
            check_flags(r);assert not r.truth_probability
            if blocked:assert not r.complete and not r.values and not r.candidates
            if r.complete:
                assert r.status==oracle.status and r.values==oracle.values,(r.status,r.values,oracle.status,oracle.values)
                z['qualified']+=1;z['actual_upstream_status_and_values']+=1
            else:assert not r.values;z['incomplete']+=1
            # Any exposed candidate is individually complete and current.
            assert all(x.complete for x in r.candidates)
            z['individually_verified_candidates']+=len(r.candidates)
        for cap in CAPS[:-1]:
            for tag,hint,eff in hints(OWNER,w.version,cap):
                a.record('refinement',(seed,regime,tag),w,i,b,cap,None,direct,val,hint,eff)
        for tag,ii in [('omitted_selection',replace(i,selection=replace(sel,declarations=sel.declarations[:-1]))),('wrong_digest',replace(i,pin=replace(pin,catalog_digest='wrong'))),('wrong_subject',replace(i,query=Query('untyped','h'))),('omitted_law',replace(i,laws=laws[:-1]))]:
            for cap in TAMPER:
                a.record('refinement',(seed,regime,tag),w,ii,b,cap,None,lambda c:direct(c,ii),lambda r,z:val(r,z,True))
        old=direct(65536)
        if old.candidates:
            bad=replace(old,candidates=tuple(replace(x,status='supported',values=(('invented','supported'),),work=0,probe=None) for x in old.candidates))
            ii=replace(i,method='prior_impact_light',prior=bad)
            a.record('refinement',(seed,regime,'adversarial_prior_order_only'),w,ii,b,65536,None,lambda c:direct(c,ii),val)
def main_run(h):
    b=bind_hkb_read(h.read);a=Audit()
    for seed in SEEDS:
        for f in (context_panel,alt_panel,source_panel,fast_panel,refinement_panel):
            try:f(a,b,h,seed)
            except Exception as e:a.errors.append({'family':f.__name__,'seed':seed,'error':str(e),'trace':traceback.format_exc(limit=5)})
    return {'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':sha256((HERE/'DISPATCH_STRESS_PROTOCOL.md').read_bytes()).hexdigest(),'base_commit':((SNAP/'BASE_COMMIT.txt') if (SNAP/'BASE_COMMIT.txt').exists() else (HERE/'DISPATCH_STRESS_BASE.txt')).read_text().strip(),'snapshot':SNAP.name,'seeds':SEEDS,'caps':CAPS,'stats':{k:dict(v) for k,v in a.stats.items()},'errors':a.errors,'canonical_public_results_sha256':a.digest.hexdigest()}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);args=p.parse_args();d=main_run(load_core(args.hkb_core));Path(args.output).write_text(json.dumps(d,indent=2,sort_keys=True));print(json.dumps(d,indent=2,sort_keys=True))
