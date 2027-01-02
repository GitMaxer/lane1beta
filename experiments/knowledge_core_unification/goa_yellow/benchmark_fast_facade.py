"""Fresh-process original/full-shared/fast/direct interface comparison."""
import os,sys,json,time,resource,importlib,random,subprocess,statistics,hashlib
from pathlib import Path
HERE=Path(__file__).parent
BASE=Path(os.environ['GOA_COLD_SNAPSHOT'])
FAST=Path(os.environ['GOA_FAST_SNAPSHOT'])
REF=Path(os.environ['GOA_U16_REFERENCE'])
LOCK='453133f9cb908eb65a597c401a65297b35270c776125e6615215a42f83ed18c7'
ARMS=('direct','menu','menu_shared','fast')
SCENARIOS=('import','read','observe')
def child(arm,scenario):
    snap=FAST if arm in ('fast','menu_shared') else BASE
    sys.path.insert(0,str(snap/'experiments/knowledge_core_unification'));sys.path.insert(0,str(REF))
    if scenario!='import':
        import hkb
        bundle=json.loads((REF/'examples/chess.json').read_text());world=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws'])
    before=set(sys.modules);rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t0=time.perf_counter_ns()
    name={'direct':'qualified_fact_read' if scenario=='observe' else 'hkb_direct','menu':'cognitive_menu','menu_shared':'cognitive_menu','fast':'fast_menu'}[arm]
    mod=importlib.import_module('goa_yellow.'+name)
    t1=time.perf_counter_ns();rss1=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;import_modules=set(sys.modules)-before
    bind_ns=catalog_ns=query_ns=0;summary=None
    if scenario!='import':
        direct=importlib.import_module('goa_yellow.hkb_direct')
        t2=time.perf_counter_ns();binding=direct.bind_hkb_read(hkb.read);t3=time.perf_counter_ns();bind_ns=t3-t2
        owner='cold_transfer';scope='Б';subject='конь';budget=100000
        if scenario=='read':
            if arm=='direct':
                t4=time.perf_counter_ns();r=direct.direct_hkb_read(binding,world,laws,scope,subject,direct.DirectBudget(max_visible_units=budget),owner=owner,generation=world.version,expected_scope_version=world.scope_versions[scope]);t5=time.perf_counter_ns()
            else:
                Query=importlib.import_module('goa_yellow.proofs').Query
                intent=mod.RelationIntent(owner,world.version,scope,Query(subject,laws[0].head),laws,mode='hkb_visible')
                t4=time.perf_counter_ns();x=mod.dispatch(world,intent,budget=budget,hkb_binding=binding);t5=time.perf_counter_ns()
                assert not x.execution_permitted;r=x.result
            summary=dict(status=r.answer.status if r.answer else r.status,values=r.answer.values if r.answer else (),logical=r.cost.visible_units)
        else:
            c=importlib.import_module('goa_yellow.law_catalog');f=importlib.import_module('goa_yellow.fact_dispatch')
            t6=time.perf_counter_ns();pin,_=c.caller_catalog_pin(binding,world,laws,owner=owner,context=scope)
            catalog=c.issue_law_catalog(binding,world,laws,pin,c.CatalogBudget(max_work_units=budget)).catalog;t7=time.perf_counter_ns();catalog_ns=t7-t6
            q=f.FactOnlyQuery(subject,laws[0].head,'observed_fact_only')
            if arm=='direct':
                t4=time.perf_counter_ns();r=mod.read_qualified_fact(world,q,catalog=catalog,pin=pin,total_work_units=budget);t5=time.perf_counter_ns()
            else:
                i=mod.ObservationIntent(pin,catalog,q)
                t4=time.perf_counter_ns();x=mod.dispatch(world,i,budget=budget,hkb_binding=binding);t5=time.perf_counter_ns()
                assert not x.execution_permitted;r=x.result
            summary=dict(status=r.status,observations=tuple((e.id,e.object,e.source) for e in r.observations),logical=r.work_units)
        query_ns=t5-t4
    rss2=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;after=set(sys.modules)-before
    def names(xs):return sorted(x for x in xs if x.startswith('goa_yellow'))
    return dict(arm=arm,scenario=scenario,import_ns=t1-t0,bind_ns=bind_ns,catalog_ns=catalog_ns,query_ns=query_ns,rss_before=rss0,rss_import=rss1,rss_final=rss2,
                modules_import=len(import_modules),modules_final=len(after),goa_import=names(import_modules),goa_final=names(after),summary=summary)
def parent():
    assert hashlib.sha256((HERE/'FAST_FACADE_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    rng=random.Random(115127);jobs=[(a,s) for a in ARMS for s in SCENARIOS];script=str(Path(__file__).resolve())
    for arm,scenario in jobs:subprocess.run([sys.executable,script,'--child',arm,scenario],check=True,capture_output=True,text=True)
    records=[]
    for rep in range(12):
        order=jobs.copy();rng.shuffle(order)
        for arm,scenario in order:
            proc=subprocess.run([sys.executable,script,'--child',arm,scenario],check=True,capture_output=True,text=True)
            z=json.loads(proc.stdout);z['repeat']=rep;records.append(z)
    for scenario in ('read','observe'):
        assert len({json.dumps(r['summary'],sort_keys=True) for r in records if r['scenario']==scenario})==1
    Path(os.environ.get('GOA_FAST_RESULT',str(HERE/'FAST_FACADE_BENCHMARK.json'))).write_text(json.dumps(records,separators=(',',':')))
    for arm,scenario in jobs:
        z=[r for r in records if r['arm']==arm and r['scenario']==scenario]
        med=lambda k:round(statistics.median(r[k] for r in z)/1e6,3)
        print(arm,scenario,'import_ms',med('import_ns'),'bind_ms',med('bind_ns'),'catalog_ms',med('catalog_ns'),'query_ms',med('query_ns'),
              'RSS import delta KiB',statistics.median(r['rss_import']-r['rss_before'] for r in z),'RSS final',statistics.median(r['rss_final'] for r in z),
              'modules',z[0]['modules_import'],'GOA',len(z[0]['goa_import']),'final GOA',len(z[0]['goa_final']))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':print(json.dumps(child(*sys.argv[2:])))
    else:parent()
