"""Fresh complex correlated local-repair hypotheses transfer panel."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import oracle,compare,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .repair_reasoning import certified_repair_analysis

def fixture(core,depth,variant,seed):
    rng=random.Random(seed);entities={f'x{i}':'T' for i in range(depth+1)}|{f'b{i}':'T' for i in range(depth)}|{f'c{i}':'T' for i in range(depth)}|{v:'T' for v in ('yes','no','outA','outB','outC')}
    roles=(core.Role('p','T','T',True),core.Role('q','T','T',False),core.Role('r','T','T',False),core.Role('g','T','T',True),core.Role('tq','T','T',False),core.Role('tr','T','T',False),core.Role('h','T','T',variant=='derived_clash'))+tuple(core.Role(f'{s}{i}','T','T',False) for s in ('m','n') for i in range(depth))
    rows=[]
    for i in range(depth):
        rows.extend([(f'x{i}','p',f'b{i}',f's{i}a'),(f'x{i}','p',f'c{i}',f's{i}b')])
        if rng.random()<.5:rows.append((f'x{i}','p',f'b{i}','independent'))
        for p in ('q','r'):
            for choice in ('b','c'):
                if variant=='convergent' or rng.random()>.15:
                    j=i+1
                    if variant=='branching' and i+2<=depth and rng.random()<.22:j=i+2
                    rows.append((f'{choice}{i}',p,f'x{j}',f'{p}{i}{choice}'))
    rows.extend([(f'x{depth}','tq','outA','tailq'),(f'x{depth}','tr','outA' if variant=='convergent' else 'outB','tailr')])
    if variant in ('guarded','derived_clash'):
        rows.extend([('x0','g','yes','yesgrp'),('x0','g','no','nogrp')])
    if variant=='derived_clash':rows.append(('x0','h','outC','external'))
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts);laws=[]
    for role,step,end in [('m','q','tq'),('n','r','tr')]:
        if seed%2:
            laws.append(core.Law(f'{role}last',('p',step,end),f'{role}{depth-1}'))
            laws.extend(core.Law(f'{role}c{i}',('p',step,f'{role}{i+1}'),f'{role}{i}') for i in range(depth-2,-1,-1));path=(f'{role}0',)
        else:
            laws.append(core.Law(f'{role}first',('p',step),f'{role}0'));laws.extend(core.Law(f'{role}c{i}',(f'{role}{i-1}','p',step),f'{role}{i}') for i in range(1,depth));path=(f'{role}{depth-1}',end)
        guard=('g','yes' if role=='m' else 'no') if variant=='guarded' else None
        laws.append(core.Law(f'{role}out',path,'h',guard=guard))
    return w,Query('x0','h'),tuple(laws)

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];caps=(32768,131072,524288,1000000);wins={str(c):Counter() for c in caps}
    methods=(('static_replay',False,False,'replay'),('indexed_replay',True,True,'replay'),('static_partition',False,False,'partition'),('indexed_partition',True,True,'partition'))
    for i,(depth,variant,rep) in enumerate(product((4,6,8),('convergent','branching','guarded','derived_clash'),(0,1))):
        w,q,laws=fixture(core,depth,variant,69000+i*23+rep);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'depth':depth,'variant':variant,'rep':rep,'expected_status':expected[0],'expected_local_or_global_repairs':len(expected[3])}
        for name,shared,indexed,mode in methods:
            x=certified_repair_analysis(b,w,p,q,laws,total_work_units=FULL.max_work_units,budget=FULL,shared=shared,indexed=indexed,completeness_mode=mode);row[name]={'complete':x.complete,'work':x.work,'read_work':x.read_work,'verification_work':x.verification_work,'reason':x.reason}
            if x.complete:
                row[name]['cases']=len(x.result.cases)
                if not compare(x.result,expected):errors.append((row,'full_mismatch'))
            for cap in caps:
                r=certified_repair_analysis(b,w,p,q,laws,total_work_units=cap,budget=FULL,shared=shared,indexed=indexed,completeness_mode=mode)
                if r.complete:
                    wins[str(cap)][name]+=1
                    if not compare(r.result,expected):errors.append((row,cap,'cap_mismatch'))
                elif r.result is not None:errors.append((row,cap,'partial'))
                assert r.work<=cap
        rows.append(row)
    return {'fresh_cases':len(rows),'equal_pooled_certified_caps':wins,'rows':rows,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2));assert not r['errors']
if __name__=='__main__':main()
