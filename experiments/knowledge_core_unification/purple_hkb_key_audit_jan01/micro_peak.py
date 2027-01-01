"""Focused independent traced-transaction ablation: list vs first-preimage undo."""
from dataclasses import replace
import json,sys,subprocess,tracemalloc
from ..hkb.bound_world import world,report
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_delta_issuance_jan01.issuance import Gate as Old,Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal as old_seal
from ..purple_hkb_compact_issuance_jan01.issuance import Gate as Compact
from ..purple_hkb_compact_issuance_jan01.directory import seal
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal
from .issuance import Gate
from .coalesced import CoalescedGate
from .bench import measure

def run(kind,seed,n):
    w=world(seed,n)
    g={"old":Old,"compact":Compact,"key":Gate,"first":CoalescedGate}[kind](HybridMemory.acquire(w.body,("sense",),width=512,seed=seed),w.body)
    seal_fn=old_seal if kind=="old" else seal
    names=[f"held-{i}" for i in range(3,35)]
    ops=[Write(report("obs-"+s,grp,s,w.states[f"held-{(i+41)%n}"],revision=1),0) for i,s in enumerate(names) for grp in ("red","blue")]
    out=dict(kind=kind,seed=seed,n=n,steps=[])
    prior=g.issued
    def fail():
        try:g.commit(g.prepare(prior,ops[:-1]+[replace(ops[-1],expected_prior=99)]));raise AssertionError()
        except ValueError:pass
    tracemalloc.start();_,rollback=measure(fail,True);tracemalloc.stop()
    assert g.issued is prior and prior.current()
    out["rollback"]=dict(metric=rollback,mutations=getattr(g.guard.tracker,"total_mutations",None),
                          unique=getattr(g.guard.tracker,"last_unique",None))
    for label,op in [("wide 64-source revise",ops),("wide 64-source revoke",None)]:
        if op is None:op=[Revoke(_receipt(w.body._active["obs-"+s+"."+grp][0])) for s in names for grp in ("red","blue")]
        tracemalloc.start()
        delta,source=measure(lambda:g.commit(g.prepare(g.issued,op)),True)
        candidate,refresh=measure(lambda:g.issued.memory.refresh(),True)
        result,issue=measure(lambda:g.issue(candidate,delta),True)
        tracemalloc.stop()
        assert result.current() and CompleteSeal.issue(result.memory,w.body).count==result.count
        out["steps"].append(dict(label=label,source=source,refresh=refresh,issue=issue,root=seal_fn(result.root),generation=result.generation,
                                 mutations=getattr(g.guard.tracker,"total_mutations",None),unique=getattr(g.guard.tracker,"last_unique",None)))
    return out
if __name__=="__main__":
    if len(sys.argv)>2:
        _,kind,seed,n=sys.argv;print(json.dumps(run(kind,int(seed),int(n))))
    else:
        for i,(seed,n) in enumerate(((270313,512),(270317,1024))):
            pair=("old","compact") if len(sys.argv)>1 else ("key","first")
            kinds=pair if i==0 else tuple(reversed(pair));group=[]
            for kind in kinds:
                proc=subprocess.run([sys.executable,"-m",__package__+".micro_peak",kind,str(seed),str(n)],text=True,capture_output=True,check=True)
                result=json.loads(proc.stdout);group.append(result);print(json.dumps(result),flush=True)
            assert [(s["root"],s["generation"]) for s in group[0]["steps"]]==[(s["root"],s["generation"]) for s in group[1]["steps"]]
