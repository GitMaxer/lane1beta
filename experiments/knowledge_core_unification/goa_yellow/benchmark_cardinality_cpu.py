"""Fresh-process CPU / Python allocation / RSS calibration; no runtime changes."""
import argparse,gc,json,os,platform,random,resource,statistics,subprocess,sys,time,tracemalloc
from pathlib import Path

SEEDS=(441071,441083);FAMILIES=('functional_pair','cycle_typed','source_rich');MODES=('large','legacy','view_selected_root','grouped_root')


def cases():
    out=[]
    for seed in SEEDS:
        for n in (128,512):
            for f in FAMILIES:
                for mode in MODES:out.append(dict(seed=seed,n=n,family=f,mode=mode,factor=10000,prefix=0,panel='common'))
        for n in (1024,4096):
            for f in FAMILIES:out.append(dict(seed=seed,n=n,family=f,mode='large',factor=300,prefix=0,panel='large'))
            out.append(dict(seed=seed,n=n,family='source_rich',mode='large',factor=100,prefix=0,panel='low_refusal'))
    for prefix in (1024,8192):
        for mode in ('large','legacy'):out.append(dict(seed=SEEDS[0],n=128,family='source_rich',mode=mode,factor=10000,prefix=prefix,panel='long_id'))
    return out


def rss():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):return int(line.split()[1])
    except OSError:pass
    return None


def stamp():return time.process_time_ns(),time.perf_counter_ns()
def diff(start):return dict(cpu_ns=time.process_time_ns()-start[0],wall_ns=time.perf_counter_ns()-start[1])
def highwater():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def worker(package_root,reference,job):
    sys.path.insert(0,str(package_root));os.environ['GOA_HKB_CORE_PATH']=str(reference)
    t=stamp()
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import dispatch,LargeCardinalityIntent,CardinalityIntent,GraphIntent
    imported=diff(t)
    t=stamp()
    from experiments.knowledge_core_unification.goa_yellow.benchmark_large_cardinality_admission import fixture
    from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    h,classify,Request,B,e,v=load_actual();binding=bind_hkb_read(h.read)
    w,q,spec=fixture(h,Request,job['n'],job['family'],job['seed'])
    if job['prefix']:
        # Uniform common prefix preserves exact typed equality and lex order.
        prefix='p'*job['prefix'];rename=lambda x:prefix+x
        w=h.Map({rename(k):rename(v) for k,v in w.entities.items()},tuple(h.Role(rename(r.name),rename(r.domain),rename(r.target),r.functional) for r in w.roles),tuple(h.Fact(rename(f.key),rename(f.scope),rename(f.subject),rename(f.role),rename(f.obj),rename(f.source)) for f in w.facts))
        q=Request(rename(q.owner),w.version,rename(q.context),tuple(rename(x) for x in q.roles),q.depth,subjects=tuple(rename(x) for x in q.subjects),expected_scope_version=w.scope_versions[rename(q.context)],domain_dispatch=q.domain_dispatch)
    mode=job['mode'];cap=job['n']*job['factor'];build='exact'
    if mode=='large':intent=LargeCardinalityIntent(q,job['n'])
    elif mode=='legacy':intent=CardinalityIntent(q)
    else:intent=GraphIntent(q,solver='independent_certificate');build=mode.removesuffix('_root')
    setup=diff(t);del spec
    def run():return dispatch(w,intent,budget=cap,hkb_binding=binding,build_mode=build)
    def result(r):
        assert r.charged<=r.effective_budget and not r.execution_permitted
        count=None
        if r.result is not None:count=r.result.cardinality if mode in ('large','legacy') else len(r.result.search.witness)
        return dict(cert=r.independently_certified,count=count,work=r.charged,status=r.status,reason=r.reason)
    out=dict(**job,python=platform.python_version(),import_time=imported,setup_time=setup)
    gc.collect()
    if job['measurement']=='cpu':
        base_rss=rss();base_peak=highwater();times=[];observed=None
        for i in range(5):
            gc.collect();t=stamp();r=run();timing=diff(t);timing.update(rss_kib=rss(),peak_rss_kib=highwater());times.append(timing)
            observed0=result(r);assert observed is None or observed==observed0;observed=observed0;del r
        out.update(outcome=observed,baseline_rss_kib=base_rss,baseline_peak_rss_kib=base_peak,times=times)
    else:
        tracemalloc.start();base,_=tracemalloc.get_traced_memory();tracemalloc.reset_peak();r=run();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        out.update(outcome=result(r),python_peak_bytes=max(0,peak-base),python_retained_bytes=max(0,current-base));del r
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker');a=p.parse_args()
    if a.worker:print(json.dumps(worker(a.package_root,a.reference,json.loads(a.worker)),separators=(',',':')));return
    if not a.output:p.error('--output required for panel')
    jobs=[]
    for c in cases():
        for i in range(2):jobs.append(dict(**c,measurement='cpu',rep=i))
        jobs.append(dict(**c,measurement='python_alloc',rep=0))
    random.Random(99071).shuffle(jobs);rows=[]
    for i,job in enumerate(jobs):
        argv=[sys.executable,str(Path(__file__).resolve()),'--package-root',str(a.package_root.resolve()),'--reference',str(a.reference.resolve()),'--worker',json.dumps(job,separators=(',',':'))]
        cp=subprocess.run(argv,capture_output=True,text=True,check=True,timeout=180);r=json.loads(cp.stdout);rows.append(r)
        print(i+1,len(jobs),job['panel'],job['n'],job['family'],job['mode'],job['measurement'],r['outcome']['cert'],flush=True)
    # Equality of logical outcome and debit across measurements/processes.
    grouped={}
    for r in rows:
        k=tuple(r[x] for x in ('panel','seed','n','family','mode','factor','prefix'));o=r['outcome'];assert grouped.setdefault(k,o)==o
    a.output.write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
