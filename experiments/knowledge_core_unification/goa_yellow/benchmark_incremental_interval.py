"""Fresh actual HKB odd-cycle/compatibility interval continuation evaluation."""
from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,random
try:
    from .incremental_interval import IncrementalIntervalSearch,audit_interval_state
    from .benchmark_interval_metareasoning import execute,probe,combine,target,value,Interval,Attempt
    from .operators import max_clique
    from .budget_audit import audit_search_result
    from .benchmark_clique_routing import make_case,independent_pairs,exact_oracle,load_actual
    from .fact_compatibility import fact_graph
    from .hkb_direct import bind_hkb_read
except ImportError:
    from incremental_interval import IncrementalIntervalSearch,audit_interval_state
    from benchmark_interval_metareasoning import execute,probe,combine,target,value,Interval,Attempt
    from anytime_snapshot.operators import max_clique
    from anytime_snapshot.budget_audit import audit_search_result
    from benchmark_clique_routing import make_case,independent_pairs,exact_oracle,load_actual
    from anytime_snapshot.fact_compatibility import fact_graph
    from anytime_snapshot.hkb_direct import bind_hkb_read

SEEDS=tuple(range(224101,224109))
FAMILIES=('dense','chain','functional_buckets','mixed','source_alias','cycle_join','paired_cycles','cycle_chord')
SIZES=(13,25,65)
FACTORS=(20,60,200,600)
POLICIES=('cover','root','root_opt','hybrid','clique_opt','restart_cover','restart_root','restart_root_opt','restart_hybrid','restart_clique_opt','incremental_once','incremental_two','incremental_three')

def fixture(core,seed,task,family,n):
    if family in ('cycle_join','paired_cycles','cycle_chord'):
        # Actual typed same-source joins induce odd cycle compatibility.
        # Distinct source groups / chord observations generate nontrivial
        # certificate frontier, not abstract proximity or fabricated edges.
        rng=random.Random(seed*491+task);entities={f'x{i}':'T' for i in range(n)};rows=[]
        if family=='paired_cycles':
            k=(n//2)|1
            blocks=(tuple(range(k)),tuple(range(k,n)))
        else:blocks=(tuple(range(n)),)
        for bi,block in enumerate(blocks):
            for j,a in enumerate(block):
                b=block[(j+1)%len(block)]
                if family=='cycle_chord' and j%5==1:b=block[(j+2)%len(block)]
                rows.append((f'x{a}',f'x{b}',f'source{bi}'))
        rng.shuffle(rows)
        obs=tuple(core.Fact(f'f{i:04d}','C',a,'r',b,s) for i,(a,b,s) in enumerate(rows))
        w=core.Map(entities,(core.Role('r','T','T',False),),obs)
        c=SimpleNamespace(world=w,keys=tuple(f.key for f in obs))
    else:c=make_case(core,seed,task,family,n=n)
    ids,yes,no=independent_pairs(c);opt=exact_oracle(yes)
    fg=fact_graph(c.world,scope='C',version=c.world.version,scope_version=c.world.scope_versions['C'],
                  keys=c.keys,budget=n+n*(n-1)//2,build_budget=10**8,constructor='selected')
    assert fg.complete and fg.build_receipt.ok and fg.graph.ids==ids
    g=fg.graph
    assert all(g.rows[i]==sum(1<<j for j in yes[i]) and g.forbidden[i]==sum(1<<j for j in no[i]) for i in range(n))
    return c.world,fg,opt,fg.work+fg.build_receipt.work

def run_incremental(binding,world,fg,cap,stages):
    token=object();session=IncrementalIntervalSearch(binding,world,fg,token=token,total_budget=cap)
    steps=[];last=None
    for allowance in stages:
        remaining=cap-(steps[-1].total_work if steps else 0)
        if remaining<=0 or (last and last.lower==last.upper):break
        z=session.advance(world,fg,token=token,budget=min(allowance,remaining));steps.append(z)
        if z.ok:
            if last:
                assert z.lower>=last.lower and z.upper<=last.upper,(last.lower,last.upper,z.lower,z.upper)
            last=z
    total=steps[-1].total_work if steps else 0
    return (last, total, sum(x.audit_work for x in steps),sum(x.solver_work for x in steps),sum(x.new_splits for x in steps),len(steps))

def run_operator(g,mode,cap):
    if mode!='clique_opt':return execute(g,mode,cap)
    # Algorithm-complete exact clique search is not an independently proven
    # upper bound. Only audited witness + trivial n upper, then intersect
    # with current independent cover certificate if present.
    if cap<=0:return Attempt(None,0,0,0)
    r=max_clique(g,cap)
    a=audit_search_result(g,r,operator='max_clique_color',solver_budget=cap,audit_budget=cap-r.work)
    z=Interval(len(r.witness),g.size,(('clique_opt',r,a),),g) if a.ok else None
    return Attempt(z,r.work+a.work,r.work,a.work)

def run_case(binding,w,fg,opt,bw,cap,policy):
    g=fg.graph;z=None;used=audit=solver=splits=calls=0
    if policy in ('cover','root','root_opt','hybrid','clique_opt'):
        a=run_operator(g,policy,cap-1);z=a.interval;used=a.work+1;audit=a.audit_work;solver=a.solver_work;calls=1
    elif policy.startswith('restart_'):
        p=probe(g,cap);z=p.interval;used=p.work;audit=p.audit_work;solver=p.solver_work;calls=1
        if not (z is not None and z.gap==0) and cap-used>4:
            a=run_operator(g,policy[8:],cap-used-4);z=combine(z,a.interval);used+=a.work+4;audit+=a.audit_work;solver+=a.solver_work;calls+=1
    else:
        if policy=='incremental_once':stages=(cap,)
        elif policy=='incremental_two':stages=(min(cap//3,24*g.size),cap)
        else:stages=(min(cap//3,24*g.size),min(cap//3,48*g.size),cap)
        r,used,audit,solver,splits,calls=run_incremental(binding,w,fg,cap,stages)
        if r is not None:z=Interval(r.lower,r.upper,(('incremental',r.state,r.audit),),g)
    assert used<=cap and (z is None or 0<=z.lower<=opt<=z.upper<=g.size)
    return {'valid':int(z is not None),'exact':int(z is not None and z.gap==0),'accepted':int(z is not None and z.gap<=target('interval',g.size)),
            'gap':g.size if z is None else z.gap,'lower':0 if z is None else z.lower,'upper':g.size if z is None else z.upper,
            'work':bw+used,'incremental_work':used,'build_work':bw,'audit_work':audit,'solver_work':solver,'splits':splits,'calls':calls,'unsafe':0}

def stats(rr):
    return {m:{k:sum(z[3][m][k] for z in rr) for k in ('valid','exact','accepted','gap','lower','upper','work','incremental_work','build_work','audit_work','solver_work','splits','calls','unsafe')}|{'queries':len(rr)} for m in POLICIES}

def run(core):
    binding=bind_hkb_read(core.read);rows=[]
    for seed in SEEDS:
        for i,family in enumerate(FAMILIES):
            for n in SIZES:
                w,fg,opt,bw=fixture(core,seed,i+n*17,family,n)
                version=w.version
                for factor in FACTORS:
                    cap=n*factor
                    out={m:run_case(binding,w,fg,opt,bw,cap,m) for m in POLICIES}
                    assert w.version==version
                    rows.append((family,n,factor,out))
    return {'summary':stats(rows),'by_family':{f:stats([r for r in rows if r[0]==f]) for f in FAMILIES},
        'by_size':{str(n):stats([r for r in rows if r[1]==n]) for n in SIZES},
        'by_factor':{str(f):stats([r for r in rows if r[2]==f]) for f in FACTORS},
        'seeds':SEEDS,'sizes':SIZES,'factors':FACTORS,
        'source_sha256':sha256(Path(__file__).with_name('incremental_interval.py').read_bytes()).hexdigest(),
        'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('anytime_snapshot') if Path(__file__).with_name('anytime_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('anytime_cover.py','root_certificate.py','hybrid_clique.py','budget_audit.py','fact_compatibility.py','operators.py','graph_builder.py','constructor_selector.py','transpose_graph.py','hkb_direct.py')},
        'scope':'actual pinned immutable HKB typed-source pair graph; independent audited current branch partition, greedy lower and root color cover; no truth/identity or native authority'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
