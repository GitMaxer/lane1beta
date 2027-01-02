"""Incremental verified delta versus repeated full partition audit, same graphs/caps."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import json
try:
    from .incremental_interval_delta import _issue_trusted_current_graph
    from .incremental_interval import audit_interval_state
    from .benchmark_incremental_interval import fixture,run_case,load_actual,FAMILIES
    from .hkb_direct import bind_hkb_read
except ImportError:
    from incremental_interval_delta import _issue_trusted_current_graph
    from incremental_interval import audit_interval_state
    from benchmark_incremental_interval import fixture,run_case,load_actual,FAMILIES
    from anytime_snapshot.hkb_direct import bind_hkb_read

PANELS={'paired':(tuple(range(224101,224109)),(13,25,65)),
        'fresh':(tuple(range(236101,236107)),(17,33,67)),
        'confirm':(tuple(range(247101,247107)),(19,35,69))}
FACTORS=(20,60,200,600)
CONTROLS=('cover','root_opt','restart_root_opt','incremental_once','incremental_two','incremental_three')
DELTA=('delta_once','delta_two','delta_three','delta_hybrid_three')

def delta_run(binding,w,fg,opt,bw,cap,policy):
    g=fg.graph;token=object()
    # Explicit trusted internal benchmark seam: actual internally classified
    # and independently raw-pair checked graph from fixture. Public issuer
    # requires same-call verified GraphView and internal graph build.
    s=_issue_trusted_current_graph(binding,w,fg,token=token,total_budget=cap)
    if policy=='delta_once':stages=(cap,)
    elif policy=='delta_two':stages=(min(cap//3,24*g.size),cap)
    else:stages=(min(cap//3,24*g.size),min(cap//3,48*g.size),cap)
    last=None;total=delta=full=solver=events=qa=qa_work=0;calls=0
    for i,allowance in enumerate(stages):
        rem=cap-total
        if rem<=0 or (last and last.lower==last.upper and last.final_verified):break
        if policy=='delta_hybrid_three':
            method=s.advance_final_hybrid if i==len(stages)-1 else s.advance_hybrid
        else:method=s.advance_final if i==len(stages)-1 else s.advance
        z=method(w,token=token,budget=min(allowance,rem));calls+=1
        total=z.total_work;delta+=z.delta_verify_work;full+=z.full_audit_work;solver+=z.solver_work;events+=z.events
        if z.ok:
            # Offline independent full audit of EVERY intermediate output.
            # Not used by policy or solver, separate QA cost explicitly shown.
            check=audit_interval_state(g,z.state,10**9);qa+=1;qa_work+=check.work
            assert check.ok and (check.lower,check.upper)==(z.lower,z.upper)
            assert z.lower<=opt<=z.upper
            if last:assert z.lower>=last.lower and z.upper<=last.upper
            if z.lower==z.upper:assert z.final_verified
            last=z
    assert total<=cap and total==delta+full+solver
    q=last if last and last.final_verified else None
    # Final result scoring requires independent full final audit. Verified
    # intermediate-only receipts counted separately, not silently promoted.
    return {'valid':int(q is not None),'exact':int(q is not None and q.lower==q.upper),
            'accepted':int(q is not None and q.upper-q.lower<=max(1,g.size//8)),
            'gap':g.size if q is None else q.upper-q.lower,
            'lower':0 if q is None else q.lower,'upper':g.size if q is None else q.upper,
            'work':bw+total,'incremental_work':total,'build_work':bw,'audit_work':full+delta,
            'solver_work':solver,'splits':len(q.state.splits) if q else 0,'calls':calls,'unsafe':0,
            'delta_work':delta,'full_audit_work':full,'events':events,'qa_checks':qa,'qa_work':qa_work,
            'intermediate_only':int(last is not None and q is None),'intermediate_valid':int(last is not None)}

def stats(rr):
    keys=('valid','exact','accepted','gap','lower','upper','work','incremental_work','build_work','audit_work','solver_work','splits','calls','unsafe','delta_work','full_audit_work','events','qa_checks','qa_work','intermediate_only','intermediate_valid')
    return {m:{k:sum(z[3][m].get(k,0) for z in rr) for k in keys}|{'queries':len(rr)} for m in (*CONTROLS,*DELTA)}

def hybrid_gate(rows):
    # Predeclared independent confirmation of first/final full, middle delta.
    # No held quality used in dispatch; compare matched old three-stage.
    groups={}
    for family,n,factor,arm,seed in rows:
        a=arm['incremental_three'];b=arm['delta_hybrid_three']
        for k in ('family:'+family,'size:'+str(n),'factor:'+str(factor),'owner:'+str(seed)):
            z=groups.setdefault(k,[0,0,0,0,0,0]);z[0]+=a['valid'];z[1]+=b['valid'];z[2]+=a['exact'];z[3]+=b['exact'];z[4]+=a['accepted'];z[5]+=b['accepted']
    reg={k:v for k,v in groups.items() if v[1]<v[0] or v[3]<v[2] or v[5]<v[4]}
    a=stats(rows)['incremental_three'];b=stats(rows)['delta_hybrid_three']
    return {'regressing_groups':reg,'passes':not reg and b['incremental_work']<.98*a['incremental_work']}
def run(core):
    binding=bind_hkb_read(core.read);results={}
    for part,(seeds,sizes) in PANELS.items():
        rows=[]
        for seed in seeds:
            for i,family in enumerate(FAMILIES):
                for n in sizes:
                    w,fg,opt,bw=fixture(core,seed,i+n*17,family,n);version=w.version
                    for factor in FACTORS:
                        cap=n*factor
                        arm={m:run_case(binding,w,fg,opt,bw,cap,m) for m in CONTROLS}
                        arm.update({m:delta_run(binding,w,fg,opt,bw,cap,m) for m in DELTA})
                        assert w.version==version
                        rows.append((family,n,factor,arm,seed))
        results[part]={'summary':stats(rows),'by_factor':{str(f):stats([r for r in rows if r[2]==f]) for f in FACTORS},
                       'by_size':{str(n):stats([r for r in rows if r[1]==n]) for n in sizes},
                       'by_family':{f:stats([r for r in rows if r[0]==f]) for f in FAMILIES},
                       'hybrid_gate':hybrid_gate(rows)}
    return {'panels':results,'design':PANELS,'factors':FACTORS,
            'source_pins':{p:sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ('incremental_interval.py','incremental_interval_delta.py','benchmark_incremental_interval.py')},
            'scope':'same-current pinned immutable HKB graph, trusted internal benchmark seam only; independent internal delta qualification, mandatory fresh full final audit, offline QA full audit every emitted intermediate; no truth/identity/native authority'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
