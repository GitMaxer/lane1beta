"""Tiny independent parity fixture against actual pinned GY31 implementation."""
import itertools,json
from dataclasses import asdict,replace
from pathlib import Path
from factored_count_adapter import *

def fixture(shape,n):
    names=tuple("abcd" if shape=="square" else "abc")
    domains={v:tuple(f"{v}{i:02}" for i in range(n)) for v in names}
    # directed cycle with typed edges; separator vertex cover a,c (square) or a,b (triangle)
    edges=list(zip(names,names[1:]+names[:1]))
    roles=tuple(core.Role(x+y,x.upper(),y.upper(),False) for x,y in edges)
    facts=[]
    for x,y in edges:
        for i,j in itertools.product(range(n),repeat=2):
            present=shape=="square" or (j-i)%n in (0,1)
            if present:
                facts.append(core.Fact(f"{x}{y}:{i}:{j}","scope",domains[x][i],x+y,domains[y][j],"source"))
    world=core.Map({v:s.upper() for s,ds in domains.items() for v in ds},roles,tuple(facts))
    p=PatternIntent("detached",world.version,"scope",world.scope_versions["scope"],
                    tuple(PatternVariable(v,v.upper(),domains[v])for v in names),
                    tuple(PatternAtom(x,x+y,y)for x,y in edges))
    return world,p,("a","c") if shape=="square" else ("a","b")

def oracle(world,p):
    # Literal Cartesian tuples independently evaluated from raw observations.
    result={}
    for t in itertools.product(*(v.subjects for v in p.variables)):
        v=dict(zip((v.name for v in p.variables),t));witnesses=[]
        for atom in p.atoms:
            raw=tuple(f for f in world.facts if f.scope==p.context and f.subject==v[atom.left] and f.role==atom.role)
            if len({f.obj for f in raw})>1 and (world.schema[atom.role].functional or p.strict_singleton):break
            eligible=tuple(sorted(f.key for f in raw if f.obj==v[atom.right] and (atom.source_group is None or f.source==atom.source_group)))
            if not eligible:break
            witnesses.append(eligible)
        else:result[t]=tuple(witnesses)
    return result

def compact(r):
    return dict(status=r.status,reason=r.reason,count=r.pattern_count,blocks=len(r.blocks),selected=[dict(subjects=x.subjects,status=x.status,
      witness=x.observed.atom_edge_ids if x.observed else None,unresolved=[asdict(v) for v in x.unresolved_atoms]) for x in r.selected],
      expanded=len(r.expanded_patterns),count_verified=r.count_independently_verified,blocks_verified=r.blocks_independently_verified,
      selection_verified=r.selection_independently_verified,expansion_verified=r.expansion_independently_verified,current_pin=r.current_pin_verified,
      work=r.work_units,cost=asdict(r.cost),qualification=r.verification_mode,keys=r.verified_separator_keys,universe=r.separator_universe)

def run():
    from time import perf_counter_ns
    pins=verify_sources();binding=bind_hkb_read(core.read);out=[]
    for shape,n in (("square",8),("triangle",8)):
        w,p,sep=fixture(shape,n);before=w.version;expected=oracle(w,p);assert expected
        qgood=next(iter(expected));qbad=next((x for x in itertools.product(*(v.subjects for v in p.variables)) if x not in expected),None)
        def call(purpose,method="separator_adaptive",qual="support_keys",limits=FactorizedBudget(),budget=2_000_000,selected=()):
            req=CountRequest(p,sep,purpose,selected)
            start=perf_counter_ns();r=dispatch_count(binding,w,req,expected_owner="detached",work_budget=budget,limits=limits,method=method,qualification=qual)
            assert w.version==before and not r.global_fact_completeness and not r.logical_proof and not r.execution_permitted and not r.write_permitted and r.work_units<=budget
            if r.pattern_count is not None:assert r.pattern_count==len(expected) and r.count_independently_verified
            for z in r.selected:
                if z.subjects in expected:assert z.observed.atom_edge_ids==expected[z.subjects]
                else:assert z.observed is None and z.unresolved_atoms
            if r.expansion_independently_verified:
                assert {z.subjects:z.atom_edge_ids for z in r.expanded_patterns}==expected
            if r.blocks_independently_verified:
                names=tuple(v.name for v in p.variables);free=r.free_variables;unpacked=[]
                for b in r.blocks:
                    fixed=dict(zip(sep,b.separator_values))
                    for f in itertools.product(*b.free_choices):
                        d={**fixed,**dict(zip(free,f))};unpacked.append(tuple(d[x] for x in names))
                assert len(unpacked)==len(set(unpacked)) and set(unpacked)==set(expected)
            row=dict(shape=shape,n=n,expected=len(expected),purpose=purpose.value,method=method,qual=qual,limits=asdict(limits),budget=budget,
                     result=compact(r),wall_ns=perf_counter_ns()-start);out.append(row);return r
        for method,qual in (("separator_adaptive","support_keys"),("separator","full_cartesian"),("enumerate","full_cartesian"),("enumerate_independent","full_cartesian")):
            r=call(CountPurpose.COUNT,method,qual);assert r.count_independently_verified
        sel=(qgood,) if qbad is None else (qgood,qbad)
        r=call(CountPurpose.SELECTED,selected=sel);assert r.selection_independently_verified and len(r.selected)==len(sel)
        r=call(CountPurpose.BLOCKS);assert r.blocks_independently_verified
        r=call(CountPurpose.ALL);assert r.expansion_independently_verified
        r=call(CountPurpose.ALL,limits=FactorizedBudget(pattern=PatternBudget(max_rows=32768,max_patterns=1)))
        assert r.count_independently_verified and not r.expansion_independently_verified and not r.expanded_patterns
        r=call(CountPurpose.BLOCKS,limits=FactorizedBudget(max_blocks=0))
        assert r.count_independently_verified and not r.blocks_independently_verified and not r.blocks
        r=call(CountPurpose.COUNT,limits=FactorizedBudget(max_count=len(expected)-1));assert not r.count_independently_verified and r.pattern_count is None
        r=call(CountPurpose.COUNT,budget=4);assert not r.count_independently_verified and r.pattern_count is None
        # stale same-scope revision: no current count from old request
        first=w.facts[0];w2=w.revise(retract=(first.key,))
        req=CountRequest(p,sep,CountPurpose.COUNT);r=dispatch_count(binding,w2,req,expected_owner="detached",work_budget=2_000_000,limits=FactorizedBudget(),method="separator",qualification="full_cartesian")
        assert r.pattern_count is None and not r.current_pin_verified
        out.append(dict(shape=shape,purpose="stale_revision",result=compact(r)))
    result=dict(source_commit=SOURCE_COMMIT,core_commit=CORE_COMMIT,pinned_files=pins,cases=out)
    return result

if __name__=="__main__":
    r=run();Path("factored_count_receipts.json").write_text(json.dumps(r,indent=2));print([(v["shape"],v["purpose"],v["result"]["status"],v["result"]["count"],v["result"]["work"])for v in r["cases"]])
