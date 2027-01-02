"""Fresh actual HKB certified repair disambiguation question planner controls."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import small_fixture,named,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .repair_reasoning import certified_repair_analysis
from .repair_perspective import PerspectiveHypothesis,SourceRequirement,SlotRef,certified_perspective
from .repair_questions import plan_questions,verify_question_plan,QuestionBudget,Outcome
QB=QuestionBudget(max_work_units=1000000,max_questions=3,max_slots=32,max_cases=8192,max_outcomes=8192,max_states=262144,max_plan_nodes=32768)
METHODS=('exact','exact_capacity','greedy_minimax','greedy_information','slot_degree')

def multiplexer(core,seed,variant):
    rng=random.Random(seed);names=['a','b','c','d','e','v0','v1','yes','no'];entities={a:'T' for a in names};roles=tuple(core.Role(p,'T','T',p in ('g','p1','p2') or p=='h' and variant=='clash') for p in ('g','p1','p2','q','h'))
    rows=[('a','g','yes','gY'),('a','g','no','gN'),('a','p1','b','p1A'),('a','p1','c','p1B'),('a','p2','d','p2A'),('a','p2','e','p2B')]
    vals=['v0','v1'] if seed%2 else ['v1','v0']
    for i,x in enumerate(('b','c','d','e')):
        if variant=='unknown' and i==3:continue
        rows.append((x,'q',vals[i%2],f's{rng.randrange(4)}'))
    if variant=='clash':rows.append(('a','h','v0','external'))
    if seed%3==0:rows.append(('a','p1','b','corroborating'))
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=(core.Law('if_yes',('p1','q'),'h',guard=('g','yes')),core.Law('if_no',('p2','q'),'h',guard=('g','no')))
    return w,Query('a','h'),laws

def decisions(core,seed,n):
    rng=random.Random(seed);names=['a','yes','no']+[f'b{i}' for i in range(2*n)]+[f'v{i}' for i in range(max(3,n))];entities={a:'T' for a in names}
    ps=[f'p{i}' for i in range(n)];gs=[f'g{i}' for i in range(max(1,n//2))];roles=tuple(core.Role(p,'T','T',True) for p in ps+gs)+(core.Role('q','T','T',False),core.Role('r','T','T',False),core.Role('h','T','T',seed%7==0));rows=[]
    for i,p in enumerate(ps):
        rows.extend([('a',p,f'b{2*i}','sA'),('a',p,f'b{2*i+1}','sB')])
        for b in (f'b{2*i}',f'b{2*i+1}'):
            if rng.random()<.88:rows.append((b,'q',f'v{rng.randrange(max(3,n))}','q'))
            if rng.random()<.75:rows.append((b,'r',f'v{rng.randrange(max(3,n))}','r'))
    for g in gs:rows.extend([('a',g,'yes','yesgrp'),('a',g,'no','nogrp')])
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[]
    for i,p in enumerate(ps):
        guard=(rng.choice(gs),rng.choice(('yes','no'))) if rng.random()<.7 else None;laws.append(core.Law(f'l{i}',(p,rng.choice(('q','r'))),'h',guard=guard))
    return w,Query('a','h'),tuple(laws)

def independent_outputs(core,k):
    entities={'a':'T'}|{f'v{i}_{j}':'T' for i in range(k) for j in (0,1)};roles=tuple(core.Role(f'p{i}','T','T',True) for i in range(k))+(core.Role('h','T','T',False),)
    facts=tuple(core.Fact(f'f{i}_{j}',S,'a',f'p{i}',f'v{i}_{j}',f's{j}') for i in range(k) for j in (0,1));laws=tuple(core.Law(f'l{i}',(f'p{i}',),'h') for i in range(k));return core.Map(entities,roles,facts),Query('a','h'),laws

def full_assignments(a):
    fixed={(c.subject,c.predicate):c.object for c in a.fixed_choices};slots={(s.subject,s.predicate):tuple(v for v,_ in s.groups) for s in a.slots if s.conflict and (s.subject,s.predicate) not in fixed};keys=tuple(sorted(slots));rows=[]
    for vs in product(*(slots[k] for k in keys)):
        ass=dict(zip(keys,vs))|fixed;compatible=[c for c in a.cases if all(ass.get((x.subject,x.predicate))==x.object for x in c.choices)];assert len(compatible)==1
        c=compatible[0];o=Outcome(c.status,tuple(v for v,_ in c.values),None if c.conflict is None else c.conflict[:2],() if c.conflict is None else tuple(v for v,_ in c.conflict[2]));rows.append((ass,o))
    assert len(rows)==a.repair_assignments;return keys,slots,rows

def exhaustive(a,depth):
    """Independent brute force full-assignment decision trees, no memo."""
    keys,slots,rows=full_assignments(a)
    def walk(rs,asked,d):
        ambiguity=len({o for _,o in rs});best=(ambiguity,ambiguity*len(rs),0)
        if not d or ambiguity<=1:return best
        for k in keys:
            if k in asked:continue
            groups=[[r for r in rs if r[0][k]==v] for v in slots[k]];assert all(groups)
            scores=[walk(g,asked|{k},d-1) for g in groups];s=(max(x[0] for x in scores),sum(x[1] for x in scores),len(rs)+sum(x[2] for x in scores));best=min(best,s)
        return best
    return walk(rows,set(),depth)

def score(p):return p.worst_residual,p.weighted_residual,p.weighted_questions

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];checks=capacity_checks=0;verify=0;meaningful=0
    fixtures=[(f'random-{i}',*small_fixture(core,119000+i)) for i in range(80)]+[(f'mux-{i}',*multiplexer(core,120000+i,('balanced','unknown','clash')[i%3])) for i in range(18)]+[(f'decision-{i}',*decisions(core,121000+i,3+i%2)) for i in range(24)]
    for name,w,q,laws in fixtures:
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);src=certified_repair_analysis(b,w,p,q,laws,budget=FULL,total_work_units=FULL.max_work_units,shared=True,indexed=True,completeness_mode='partition')
        if not src.complete:errors.append((name,'source_incomplete',src.reason));continue
        a=src.result;expected=exhaustive(a,2);row={'case':name,'source_issue_work':src.work,'repair_assignments':a.repair_assignments,'expected_score':expected}
        for m in METHODS:
            x=plan_questions(b,w,laws,a,pin=p,query=q,budget=replace(QB,max_questions=2),repair_budget=FULL,method=m)
            if not x.plan_complete:errors.append((name,m,x.reason));continue
            row[m]={'score':score(x),'work':x.work,'input_verification_work':x.input_verification_work,'planning_work':x.planning_work,'initial_outcomes':x.initial_outcomes,'questions':len(x.questions),'status':x.status,'optimality_basis':x.optimality_basis}
            if m=='exact':
                checks+=1
                if score(x)!=expected:errors.append((name,'oracle_optimality',score(x),expected))
                if x.initial_outcomes>1:meaningful+=1
            elif m=='exact_capacity':
                capacity_checks+=1
                if score(x)!=expected:errors.append((name,'capacity_oracle_optimality',score(x),expected))
            elif score(x)<expected:errors.append((name,m,'greedy_beats_exact',score(x),expected))
            v=verify_question_plan(b,w,laws,a,x,pin=p,query=q,budget=replace(QB,max_questions=2),repair_budget=FULL)
            if not v.ok:errors.append((name,m,'verification',v.reason))
            else:verify+=1
        rows.append(row)
    # Exact caller-conditioned source hypothesis, independently certified.
    conditional=[]
    for i in range(8):
        w,q,laws=multiplexer(core,122000+i,('balanced','unknown','clash')[i%3]);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);h=PerspectiveHypothesis(p,sources=(SourceRequirement('gY' if i%2 else 'gN',(SlotRef('a','g'),)),));src=certified_perspective(b,w,p,q,laws,h,budget=FULL,total_work_units=FULL.max_work_units)
        if not src.complete or not src.admissible:errors.append(('conditioned_source',i,src.reason));continue
        x=plan_questions(b,w,laws,src.result,pin=p,query=q,hypothesis=h,budget=QB,repair_budget=FULL);expected=exhaustive(src.result.analysis,3)
        if not x.plan_complete or score(x)!=expected or any(s.predicate=='g' for s in x.questions):errors.append(('conditioned',i,x.reason))
        else:conditional.append({'i':i,'score':score(x),'work':x.work,'initial_outcomes':x.initial_outcomes,'structural_assignments':x.structural_assignments,'questions':len(x.questions)})
    scale=[];caps=(4096,16384,65536,262144,1000000);wins={str(c):Counter() for c in caps}
    for k in (3,4,5,6,7,8):
        w,q,laws=independent_outputs(core,k);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);src=certified_repair_analysis(b,w,p,q,laws,budget=FULL,total_work_units=FULL.max_work_units,shared=True,indexed=True,completeness_mode='partition');row={'slots':k,'source_issue_work':src.work,'source_complete':src.complete}
        if not src.complete:scale.append(row);continue
        a=src.result;expected=exhaustive(a,3) if k<=6 else None
        for m in METHODS:
            x=plan_questions(b,w,laws,a,pin=p,query=q,budget=QB,repair_budget=FULL,method=m);row[m]={'complete':x.plan_complete,'work':x.work,'input_verification_work':x.input_verification_work,'planning_work':x.planning_work,'score':score(x),'states':x.states,'reason':x.reason,'optimality_basis':x.optimality_basis}
            if x.plan_complete and expected is not None and (score(x)!=expected if m in ('exact','exact_capacity') else score(x)<expected):errors.append((row,'scale_score_mismatch'))
            for cap in caps:
                r=plan_questions(b,w,laws,a,pin=p,query=q,budget=replace(QB,max_work_units=cap),repair_budget=FULL,method=m)
                if r.plan_complete:
                    wins[str(cap)][m]+=1
                    if expected is not None and (score(r)!=expected if m in ('exact','exact_capacity') else score(r)<expected):errors.append((row,cap,'cap_score_mismatch'))
                elif r.nodes or r.questions or r.optimal:errors.append((row,cap,'partial_plan'))
                assert r.work<=cap
        scale.append(row)
    return {'fresh_small_cases':len(fixtures),'exact_oracle_checks':checks,'capacity_oracle_checks':capacity_checks,'meaningful_ambiguity_cases':meaningful,'independent_plan_verifications':verify,'conditioned_cases':conditional,'rows':rows,'scale':scale,'equal_pooled_plan_caps':wins,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('rows','scale','conditioned_cases')},indent=2));assert not r['errors']
if __name__=='__main__':main()
