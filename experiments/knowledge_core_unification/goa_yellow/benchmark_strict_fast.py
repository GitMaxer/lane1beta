"""Fresh process GY21 strict-path facade baseline vs dependency extraction."""
import os,sys,json,time,resource,importlib,random,subprocess,statistics,hashlib
from pathlib import Path
from dataclasses import replace
HERE=Path(__file__).parent
BASE=Path(os.environ['GOA_STRICT_BASE']);FAST=Path(os.environ['GOA_STRICT_FAST'])
REF=Path(os.environ['GOA_U16_REFERENCE'])
ARMS=('base_fast','patch_fast','base_direct','patch_direct')
SCENARIOS=('import','observed','unknown','conflict')
def child(arm,scenario):
    snap=FAST if arm.startswith('patch') else BASE
    sys.path.insert(0,str(snap));sys.path.insert(0,str(REF))
    if scenario!='import':
        import hkb
        bundle=json.loads((REF/'examples/chess.json').read_text());world=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws'])
        if scenario=='conflict':world=world.revise(add=[replace(world.records['B3'],key='bad',obj='медь')])
        owner='strict_fast';scope='А' if scenario=='unknown' else 'Б';subject='конь';predicate=laws[0].head;budget=100000
    before=set(sys.modules);rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t0=time.perf_counter_ns()
    name='fast_menu' if arm.endswith('fast') else 'path_read';mod=importlib.import_module('goa_yellow.'+name)
    t1=time.perf_counter_ns();rss1=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;import_modules=set(sys.modules)-before
    query_ns=0;summary=None
    if scenario!='import':
        Query=importlib.import_module('goa_yellow.proofs').Query;q=Query(subject,predicate)
        if arm.endswith('fast'):
            i=mod.RelationIntent(owner,world.version,scope,q,())
            t2=time.perf_counter_ns();r=mod.dispatch(world,i,budget=budget);t3=time.perf_counter_ns();assert not r.execution_permitted;x=r.result
        else:
            t2=time.perf_counter_ns();x=mod.read_path(world,owner=owner,context=scope,query=q,laws=(),budget=budget,audit_laws=False,independent_plan=True);t3=time.perf_counter_ns()
        assert x is not None and not x.execution_permitted
        summary={'stop':x.stop,'status':x.result.status if x.result is not None else 'unresolved','objects':tuple(z.object for z in x.result.witnesses) if x.result is not None else (), 'work':x.work_units,
                 'stage_mode_module':type(x.direct_stage.mode).__module__ if x.direct_stage else None,'stage_module':type(x.direct_stage).__module__ if x.direct_stage else None}
        query_ns=t3-t2
    rss2=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;after=set(sys.modules)-before
    def names(xs):return sorted(x for x in xs if x.startswith('goa_yellow'))
    if arm.startswith('patch'):
        loaded=set(names(after))
        forbidden={'goa_yellow.'+k for k in ('cognitive_menu','adaptive_routing','pipeline','pipeline_pooled','operators','fact_compatibility','goa_native','goa_native_bridge','recursive_reasoning','nested_reasoning')}
        assert not loaded&forbidden,loaded&forbidden
    return dict(arm=arm,scenario=scenario,import_ns=t1-t0,query_ns=query_ns,rss_before=rss0,rss_import=rss1,rss_final=rss2,
                modules_import=len(import_modules),modules_final=len(after),goa_import=names(import_modules),goa_final=names(after),summary=summary)
def parent():
    rng=random.Random(58219);jobs=[(a,s) for a in ARMS for s in SCENARIOS];script=str(Path(__file__).resolve())
    for arm,scenario in jobs:subprocess.run([sys.executable,script,'--child',arm,scenario],check=True,capture_output=True,text=True)
    records=[]
    for rep in range(12):
        order=jobs.copy();rng.shuffle(order)
        for arm,scenario in order:
            proc=subprocess.run([sys.executable,script,'--child',arm,scenario],check=True,capture_output=True,text=True)
            z=json.loads(proc.stdout);z['repeat']=rep;records.append(z)
    for scenario in SCENARIOS[1:]:
        assert len({json.dumps(r['summary'],sort_keys=True) for r in records if r['scenario']==scenario})==1
    out={'protocol_sha256':hashlib.sha256((HERE/'STRICT_FAST_PROTOCOL.md').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'records':records}
    Path(os.environ.get('GOA_STRICT_RESULT',str(HERE/'STRICT_FAST_BENCHMARK.json'))).write_text(json.dumps(out,separators=(',',':')))
    for arm,scenario in jobs:
        z=[r for r in records if r['arm']==arm and r['scenario']==scenario]
        med=lambda k:round(statistics.median(r[k] for r in z)/1e6,3)
        print(arm,scenario,'import_ms',med('import_ns'),'query_ms',med('query_ns'),'total_ms',round(statistics.median(r['import_ns']+r['query_ns'] for r in z)/1e6,3),'RSS final',statistics.median(r['rss_final'] for r in z),'GOA final',len(z[0]['goa_final']),'all modules final',z[0]['modules_final'])
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(*sys.argv[2:])))
    else:parent()
