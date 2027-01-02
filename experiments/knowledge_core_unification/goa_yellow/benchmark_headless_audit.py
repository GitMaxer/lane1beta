"""Audit-only nonfunctional path probe omission: explicit caller no-intermediate
receipt study. Existing direct_cap=0 API, not dispatcher default.
Independent actual Map path oracle, exact final proof parity for common
complete outcomes. No source-support or full observed+derived union claim.
"""
from .path_read import read_path
from .proofs import Query
from .hkb_direct import bind_hkb_read,_binding_current,HKBReadBinding
from .benchmark_proofs_hkb import load_core
from dataclasses import dataclass
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
import json,random
from .headless_audit_only import read_headless_nonfunctional_rule_audit,WORK,MIN_BUDGET
FAMILIES=('observed_only','single','competing','branching','guard_inactive','guard_conflict','body_conflict','unknown','stale_law','wrong_head','absent_scope','functional_control','filtered_control','no_law_control','plain_control')
CAPS=(0,16,32,64,96,128,256,512,1024,4096)
PARTS={'primary':tuple(range(371701,371705)),'held':tuple(range(372001,372005))}
FEE=WORK
@dataclass(frozen=True)
class Case:
    w:object;laws:tuple;q:Query;audit:bool;context:str;family:str;owner:int
def fixture(h,seed,f,part):
    rng=random.Random(seed*37+FAMILIES.index(f));width=rng.randrange(1,4) if part=='primary' else rng.randrange(3,8)
    entities={k:'T' for k in ('s','v','w','yes','no',*(f'a{i}' for i in range(width)),*(f'b{i}' for i in range(width)))}
    functional=f=='functional_control'
    roles=(h.Role('head','T','T',functional),h.Role('p','T','T',False),h.Role('q','T','T',f=='body_conflict'),h.Role('r','T','T',False),h.Role('g','T','T',True),h.Role('other','T','T',False))
    facts=[]
    def add(s,r,o,group='src'):
        facts.append(h.Fact(f'f{len(facts):04d}','C',s,r,o,group))
    if f in ('observed_only','competing','plain_control','functional_control','filtered_control','stale_law'):
        add('s','head','v','head')
        if not functional and f in ('competing','filtered_control'):add('s','head','w','head2')
        if functional:add('s','head','w','head2')
    if f not in ('observed_only','unknown','no_law_control'):
        for i in range(width):
            add('s','p',f'a{i}','p')
            add(f'a{i}','q',f'b{(i+rng.randrange(width))%width}','q')
            if f=='body_conflict' and i==0:add(f'a{i}','q','v','q2')
            if f=='branching' and i%2==0:add(f'a{i}','q','w','q2')
    if f=='competing':
        for i in range(width):add('s','r',f'b{i}','r')
    if f=='guard_inactive':add('s','g','no')
    if f=='guard_conflict':add('s','g','no');add('s','g','yes','g2')
    if f=='no_law_control':add('s','head','v','head')
    # Unrelated authorized HKB context retained for absent-scope tests.
    if not facts:add('v','other','w')
    w=h.Map(entities,roles,tuple(facts));ctx='missing' if f=='absent_scope' else 'C'
    guard=('g','yes') if f.startswith('guard_') else None
    law=h.Law('L',('p','q'),'other' if f=='wrong_head' else 'head',guard=guard,fit_versions=(('C','stale'),) if f=='stale_law' else ())
    laws=() if f=='no_law_control' else (law,h.Law('M',('r',),'head')) if f=='competing' else (law,)
    q=Query('s','head','w' if f=='filtered_control' else None);return Case(w,laws,q,f!='plain_control',ctx,f,seed)

def eligible(b,c):
    return type(b) is HKBReadBinding and _binding_current(b) and type(c.w) is b.map_type and c.context in c.w.scope_versions and len(c.laws)==1 and c.audit and c.q.object is None and c.w.schema[c.q.predicate].functional is False and c.w.lookup(c.context,c.q.subject,c.q.predicate)==()

def run_candidate(b,c,cap,caller_requests_headless):
    # Candidate eligibility is a paid explicit route check. For default
    # fallback preserve current path exactly (no extra work if no opt-in).
    go=caller_requests_headless and cap>=MIN_BUDGET
    if go:
        r=read_headless_nonfunctional_rule_audit(b,c.w,c.q,owner='owner',generation=c.w.version,context=c.context,scope_version=c.w.scope_versions[c.context],laws=c.laws,budget=cap,omit_intermediate_observation=True)
        assert r.read is not None and r.final_current_pin_verified and r.intermediate_observation_omitted
        return r.read,r.work_units,True
    z=read_path(c.w,owner='owner',context=c.context,query=c.q,laws=c.laws,budget=cap,audit_laws=c.audit)
    return z,z.work_units,False

def oracle(c):
    if c.family=='stale_law':return ('stale',())
    if c.family=='wrong_head':return ('invalid',())
    # Legacy strict-path audit means supplied rule witnesses only, not the
    # broader LogicalTask observed+derived union. No-law/plain controls are
    # exact baseline fallback so no new semantics.
    if not c.audit or not c.laws or c.w.schema[c.q.predicate].functional or c.q.object is not None:return None
    vals=set();conflict=False
    def slot(s,r):
        nonlocal conflict
        x={f.obj for f in c.w.lookup(c.context,s,r)}
        if c.w.schema[r].functional and len(x)>1:
            conflict=True;return set()
        return x
    for l in c.laws:
        if l.guard is not None and l.guard[1] not in slot(c.q.subject,l.guard[0]):continue
        frontier={c.q.subject}
        for role in l.path:frontier={o for s in frontier for o in slot(s,role)}
        vals|=frontier
    if conflict:return ('conflict',())
    return ('derived',tuple(sorted(vals))) if vals else ('unknown',())
def semantic(z):
    if z.stop=='stale_law':return ('stale',())
    if z.stop=='invalid_or_competing_head' or z.stop=='invalid_law':return ('invalid',())
    a=z.result
    if a is None:return None
    if a.status=='refused' and 'conflict' in a.reason:return ('conflict',())
    if a.complete and a.status in ('derived','fact','unknown'):
        return (a.status,tuple(sorted(w.object for w in a.witnesses)))
    return None

def panel(b,h,part):
    rows=[]
    for seed in PARTS[part]:
        for f in FAMILIES:
            c=fixture(h,seed,f,part);truth=oracle(c)
            # Offline fixture cohort construction, not a runtime adaptive
            # selection. The caller explicitly asks for the narrow helper
            # only in this supported test cohort. The helper independently
            # performs and charges its own actual current empty-slot lookup.
            caller_requests_headless=eligible(b,c)
            for cap in CAPS:
                a=read_path(c.w,owner='owner',context=c.context,query=c.q,laws=c.laws,budget=cap,audit_laws=c.audit)
                z,work,go=run_candidate(b,c,cap,caller_requests_headless);assert work<=cap and a.work_units<=cap and not a.execution_permitted and not z.execution_permitted
                sa,sz=semantic(a),semantic(z)
                if go and truth is not None:
                    if sa is not None:assert sa==truth,(f,sa,truth)
                    if sz is not None:assert sz==truth,(f,sz,truth)
                if not go:assert a==z and work==a.work_units
                common=a.result is not None and z.result is not None and sa is not None and sz is not None
                if go and common:
                    assert sa==sz
                    if sa[0] in ('derived','unknown'):assert a.result==z.result and a.plan.view==z.plan.view and a.independent_plan==z.independent_plan
                if go and sz is not None and sz[0]=='derived':assert z.plan.complete and z.independent_plan and z.verified_view.ok
                rows.append(dict(owner=seed,f=f,cap=cap,eligible=go,base=sa is not None,candidate=sz is not None,base_work=a.work_units,candidate_work=work,common=common,base_stop=a.stop,candidate_stop=z.stop,
                                 base_direct_intermediate=bool(a.direct_stage and a.direct_stage.result and a.direct_stage.result.status=='fact')))
    return rows

def summarize(rr):
    elig=[x for x in rr if x['eligible']]
    d={'attempts':len(rr),'eligible':len(elig),'baseline_qualified':sum(x['base'] for x in elig),'candidate_qualified':sum(x['candidate'] for x in elig),'baseline_work':sum(x['base_work'] for x in elig),'candidate_work':sum(x['candidate_work'] for x in elig),'common_result_parity':sum(x['common'] for x in elig),'baseline_direct_fact_intermediates_omitted':sum(x['base_direct_intermediate'] for x in elig),'baseline_only':sum(x['base'] and not x['candidate'] for x in elig),'candidate_only':sum(x['candidate'] and not x['base'] for x in elig),'fallback_exact':len(rr)-len(elig)}
    d['regressions_by_family']={f:sum(x['base'] and not x['candidate'] for x in elig if x['f']==f) for f in FAMILIES if any(x['base'] and not x['candidate'] for x in elig if x['f']==f)}
    d['by_cap']={str(c):{k:sum(x[k] for x in elig if x['cap']==c) for k in ('base','candidate','base_work','candidate_work')} for c in CAPS}
    return d

def run(h):
    b=bind_hkb_read(h.read);return {'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'wrapper_sha256':sha256(Path(__file__).with_name('headless_audit_only.py').read_bytes()).hexdigest(),'scope':'explicit no-intermediate diagnostic opt-in, actual observed-empty nonfunctional unfiltered strict-path rule audit cap>=92 only; existing direct_cap=0 API, not default, conditional formula only','parts':PARTS,'caps':CAPS,'primary':summarize(panel(b,h,'primary')),'held':summarize(panel(b,h,'held'))}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
