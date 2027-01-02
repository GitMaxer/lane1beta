"""Fresh exact capacity-bound planner transfer and counterexamples."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import FULL,S
from .benchmark_repair_questions import decisions,multiplexer,exhaustive,score,QB
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .repair_reasoning import certified_repair_analysis
from .repair_questions import plan_questions,verify_question_plan

def independent_arity(core,cards):
    entities={'a':'T'}|{f'v{i}_{j}':'T' for i,k in enumerate(cards) for j in range(k)};roles=tuple(core.Role(f'p{i}','T','T',True) for i in range(len(cards)))+(core.Role('h','T','T',False),)
    facts=tuple(core.Fact(f'f{i}_{j}',S,'a',f'p{i}',f'v{i}_{j}',f's{j}') for i,k in enumerate(cards) for j in range(k));laws=tuple(core.Law(f'l{i}',(f'p{i}',),'h') for i in range(len(cards)));return core.Map(entities,roles,facts),Query('a','h'),laws

def xor_plus(core,seed):
    # Four distinct outcome signatures require three binary decisions: xor of
    # two slots plus an independent value. Capacity bound for depth2 is 1,
    # unattainable; theorem must not manufacture an optimum.
    entities={a:'T' for a in ('a','b','c','d','e','f','g','yes','no')};roles=tuple(core.Role(p,'T','T',p in ('p','guard','p2')) for p in ('p','guard','p2','q','r','h'))
    rows=[('a','p','b','b'),('a','p','c','c'),('a','guard','yes','y'),('a','guard','no','n'),('a','p2','f','f'),('a','p2','g','g'),('b','q','d','s'),('c','q','e','s'),('b','r','e','s'),('c','r','d','s')]
    if seed%2:rows.append(('a','p','b','corrob'))
    w=core.Map(entities,roles,tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)));laws=(core.Law('yes',('p','q'),'h',guard=('guard','yes')),core.Law('no',('p','r'),'h',guard=('guard','no')),core.Law('extra',('p2',),'h'));return w,Query('a','h'),laws

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];wins={str(c):Counter() for c in (4096,16384,65536,262144,1000000)}
    panels=[]
    for i,cards in enumerate(((2,2,2),(2,2,2,2),(2,2,2,2,2),(3,3),(3,3,3),(3,3,3,3),(2,3,3),(2,2,3,3),(2,2,2,3,3),(2,3,2,3),(3,3,2,2),(2,2,2,2,3))):panels.append((f'arity-{i}',2 if i%2 else 3,*independent_arity(core,cards)))
    panels.extend((f'mux-{i}',2,*multiplexer(core,135000+i,('balanced','unknown','clash')[i%3])) for i in range(9))
    panels.extend((f'xorplus-{i}',2,*xor_plus(core,136000+i)) for i in range(4))
    panels.extend((f'decision-{i}',2,*decisions(core,137000+i,3+i%2)) for i in range(9))
    for name,depth,w,q,laws in panels:
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);src=certified_repair_analysis(b,w,pin,q,laws,budget=FULL,total_work_units=FULL.max_work_units,shared=True,indexed=True,completeness_mode='partition')
        if not src.complete:errors.append((name,'source_incomplete',src.reason));continue
        a=src.result;expected=exhaustive(a,depth);row={'case':name,'depth':depth,'expected_score':expected,'repairs':a.repair_assignments}
        for m in ('exact','exact_capacity','greedy_minimax','greedy_information'):
            x=plan_questions(b,w,laws,a,pin=pin,query=q,budget=replace(QB,max_questions=depth),repair_budget=FULL,method=m)
            row[m]={'complete':x.plan_complete,'work':x.work,'score':score(x),'basis':x.optimality_basis}
            if not x.plan_complete or (score(x)!=expected if m.startswith('exact') else score(x)<expected):errors.append((row,'full_score_mismatch'))
            if x.plan_complete and m=='exact_capacity':
                v=verify_question_plan(b,w,laws,a,x,pin=pin,query=q,budget=replace(QB,max_questions=depth),repair_budget=FULL,check_optimal=True)
                if not v.ok:errors.append((row,'independent_optimality_verifier',v.reason))
            for cap in map(int,wins):
                r=plan_questions(b,w,laws,a,pin=pin,query=q,budget=replace(QB,max_questions=depth,max_work_units=cap),repair_budget=FULL,method=m)
                if r.plan_complete:
                    wins[str(cap)][m]+=1
                    if score(r)!=expected if m.startswith('exact') else score(r)<expected:errors.append((row,cap,'cap_score_mismatch'))
                elif r.nodes or r.questions or r.optimal:errors.append((row,cap,'partial_plan'))
                assert r.work<=cap
        rows.append(row)
    return {'fresh_cases':len(rows),'equal_pooled_plan_caps':wins,'rows':rows,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2));assert not r['errors']
if __name__=='__main__':main()
