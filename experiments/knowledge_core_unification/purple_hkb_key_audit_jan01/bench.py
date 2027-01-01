"""Fresh independent three-gate workloads; per-child process RSS observations."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json,os,resource,subprocess,sys,threading,tracemalloc
from ..hkb.bound_world import world,report
from ..hkb.body import _receipt
from ..hkb.contract import encode
from ..hkb.superposition import Memory
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory
from ..purple_hkb_delta_issuance_jan01.issuance import Gate as Old,Write,Revoke
from ..purple_hkb_delta_issuance_jan01 import directory as od
from ..purple_hkb_compact_issuance_jan01.issuance import Gate as Compact
from ..purple_hkb_compact_issuance_jan01 import directory as cd
from ..purple_hkb_compact_issuance_jan01.accounting import sizes,wire
from .issuance import Gate as New

GATES={"old":Old,"compact":Compact,"key":New}
CASES=((270101,128,256,"stock"),(270103,512,512,"hybrid"),(270107,1024,512,"hybrid"))
PAGE=os.sysconf("SC_PAGE_SIZE")
def rss():
    with open("/proc/self/statm") as f:return int(f.read().split()[1])*PAGE
def measure(fn,trace=False):
    if trace:
        before=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
        start=perf_counter();value=fn();elapsed=(perf_counter()-start)*1000
        after,peak=tracemalloc.get_traced_memory()
        return value,dict(ms=elapsed,trace_peak=peak-before,trace_retained=after-before)
    before=rss();peak=[before];stop=threading.Event()
    def sample():
        while not stop.wait(.002):peak[0]=max(peak[0],rss())
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    start=perf_counter();value=fn();elapsed=(perf_counter()-start)*1000
    after=rss();stop.set();thread.join()
    return value,dict(ms=elapsed,rss_before=before,rss_after=after,rss_peak_sampled=max(peak[0],after),
                      rss_peak_increment=max(peak[0],after)-before,process_high_water=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
def run(kind,seed,n,width,codec_kind,trace=False):
    w=world(seed,n)
    codec=Memory if codec_kind=="stock" else HybridMemory
    m=codec.acquire(w.body,("sense",),width=width,seed=seed)
    if trace:tracemalloc.start()
    d=od if kind=="old" else cd
    g,boot=measure(lambda:GATES[kind](m,w.body),trace)
    result=dict(kind=kind,seed=seed,n=n,width=width,codec=codec_kind,trace=trace,
                boot=dict(metric=boot,heap=sizes(g),wire=wire(g),root=d.seal(g.issued.root)),steps=[],rollbacks=[])
    prior_rows=d.records(g.issued.root)
    def step(label,ops):
        nonlocal prior_rows
        delta,source=measure(lambda:g.commit(g.prepare(g.issued,ops)),trace)
        candidate,refresh=measure(lambda:g.issued.memory.refresh(),trace)
        pending=sizes(g,(candidate,))
        out,issue=measure(lambda:g.issue(candidate,delta),trace)
        # Exact full verification independent of timed mutation/issue.
        actual=_source_inventory(w.body,("sense",))
        rows=d.records(out.root);expected={k:(hex(slot.mask),slot.proof) for k,(slot,_field) in actual.items()}
        assert rows==expected and out.count==len(rows)
        full=CompleteSeal.issue(out.memory,w.body)
        pin=sha256(encode([(k,mask,proof) for k,(mask,proof) in sorted(rows.items())])).hexdigest()
        assert pin==full.directory_pin
        result["steps"].append(dict(label=label,ops=len(ops),slots=out.count,
            protected=sum(rows.get(k)==v for k,v in prior_rows.items()),root=d.seal(out.root),generation=out.generation,
            full_pin=pin,source=source,refresh=refresh,issue=issue,total_ms=source["ms"]+refresh["ms"]+issue["ms"],
            pending_heap=pending,steady_heap=sizes(g),steady_wire=wire(g),metrics=out.metrics))
        prior_rows=rows
    def rollback(label,ops):
        prior=g.issued;root=prior.root;a=w.body._atlas
        refs=(a._index,a._sources,a._heads,a._history,w.body._active,w.body._postings,w.body._counts,w.body._members,w.body._journal)
        old_epoch=a.epoch;old_raw=a._raw_bytes;old_wire=wire(g)
        def fail():
            try:g.commit(g.prepare(prior,ops));raise AssertionError("partial accepted")
            except ValueError:pass
        _,metric=measure(fail,trace)
        assert prior.current() and g.issued is prior and prior.root is root
        assert all(x is y for x,y in zip(refs,(a._index,a._sources,a._heads,a._history,w.body._active,w.body._postings,w.body._counts,w.body._members,w.body._journal)))
        assert a.epoch==old_epoch and a._raw_bytes==old_raw and wire(g)==old_wire
        result["rollbacks"].append(dict(label=label,ops=len(ops),metric=metric,exact_identity=True,heap=sizes(g),wire=wire(g)))
    who="held-1";same_mask={k:(.2,.3,.5) for k in w.states[who]}
    narrow=[Write(report("obs-"+who,grp,who,same_mask,revision=1),0) for grp in ("red","blue")]
    rollback("narrow partial CAS",[narrow[0],replace(narrow[1],expected_prior=99)])
    step("narrow two-source revision",narrow)
    step("exact two-source replay",[replace(op,expected_prior=1) for op in narrow])
    step("new independent context",[Write(report("new-context",grp,"held-0",w.states["held-2"],place=("lab","south",7)),None) for grp in ("red","blue")])
    step("cross-context conflicting event",[Write(report("obs-"+who,"green",who,w.states["held-3"],place=("lab","south",7)),None)])
    step("revoke conflicting event",[Revoke(_receipt(w.body._active["obs-"+who+".green"][0]))])
    names=[f"held-{i}" for i in range(3,27)]
    ops=[Write(report("obs-"+s,grp,s,w.states[f"held-{(i+29)%n}"],revision=1),0) for i,s in enumerate(names) for grp in ("red","blue")]
    rollback("wide 48-source partial CAS",ops[:-1]+[replace(ops[-1],expected_prior=99)])
    step("wide 48-source revise",ops)
    step("wide 48-source revoke",[Revoke(_receipt(w.body._active["obs-"+s+"."+grp][0])) for s in names for grp in ("red","blue")])
    step("wide 48-source reacquire",[Write(report("obs-"+s,grp,s,w.states[s],revision=2),1) for s in names for grp in ("red","blue")])
    step("revoke independent context",[Revoke(_receipt(w.body._active["new-context."+grp][0])) for grp in ("red","blue")])
    result["final_process_high_water"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if trace:tracemalloc.stop()
    return result
def orchestrate(trace=False):
    cases=CASES if not trace else ((270211,512,512,"hybrid"),(270213,1024,512,"hybrid"))
    all_results=[]
    for i,c in enumerate(cases):
        order=list(GATES);order=order[i%3:]+order[:i%3]
        group=[]
        for kind in order:
            args=[sys.executable,"-m",__package__+".bench","child",kind,*map(str,c),str(int(trace))]
            proc=subprocess.run(args,text=True,capture_output=True,check=True)
            result=json.loads(proc.stdout);group.append(result)
            print(json.dumps(result),flush=True)
        for ix in range(len(group[0]["steps"])):
            steps=[r["steps"][ix] for r in group]
            assert len({(s["root"],s["generation"],s["full_pin"],s["slots"],s["protected"]) for s in steps})==1
        assert len({r["boot"]["root"] for r in group})==1
        all_results.extend(group)
    return all_results
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="child":
        _,_,kind,seed,n,width,codec,trace=sys.argv
        print(json.dumps(run(kind,int(seed),int(n),int(width),codec,bool(int(trace)))))
    else:orchestrate(len(sys.argv)>1 and sys.argv[1]=="trace")
