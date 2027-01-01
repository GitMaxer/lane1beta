"""Focused independent traced-allocation panel on 2400 actual source receipts."""
from dataclasses import replace
import json,sys,subprocess,tracemalloc
from ..hkb.bound_world import report
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_key_audit_jan01.bench import measure
from ..purple_hkb_compact_issuance_jan01.directory import seal
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal
from .atlas import bootstrap
from .bench import GATES,build,read_probe
def run(kind,seed=271307,n=1200):
    o,states=build(kind,seed,n);m=HybridMemory.acquire(o,("sense",),width=512,seed=seed)
    tracemalloc.start();g,boot=measure(lambda:GATES[kind](m,o),True);tracemalloc.stop()
    out=dict(kind=kind,seed=seed,n=n,boot=boot,steps=[])
    prior=g.issued;a=o._atlas;state=getattr(a,"_state",None);last=getattr(a,"_last_delta",None)
    names=[f"held-{i}"for i in range(3,27)]
    ops=[Write(report("obs-"+s,grp,s,states[f"held-{(i+29)%n}"],revision=1),0)for i,s in enumerate(names)for grp in ("red","blue")]
    def fail():
        try:g.commit(g.prepare(prior,ops[:-1]+[replace(ops[-1],expected_prior=99)]));raise AssertionError()
        except ValueError:pass
    tracemalloc.start();_,rollback=measure(fail,True);tracemalloc.stop()
    assert g.issued is prior and prior.current() and getattr(a,"_state",None)is state and getattr(a,"_last_delta",None)is last
    out["rollback"]=rollback
    for label,op in [("wide 48-source revise",ops),("wide 48-source revoke",None)]:
        if op is None:op=[Revoke(_receipt(o._active["obs-"+s+"."+grp][0]))for s in names for grp in ("red","blue")]
        tracemalloc.start()
        d,source=measure(lambda:g.commit(g.prepare(g.issued,op)),True)
        candidate,refresh=measure(lambda:g.issued.memory.refresh(),True)
        result,issue=measure(lambda:g.issue(candidate,d),True)
        tracemalloc.stop()
        full=bootstrap(o)
        assert result.current() and CompleteSeal.issue(result.memory,o).count==result.count
        assert kind!="persistent" or full.seal==a._state.seal
        out["steps"].append(dict(label=label,source=source,refresh=refresh,issue=issue,root=seal(result.root),atlas_root=full.seal.hex(),generation=result.generation))
        del full,d,candidate,result
    o._cache.clear();o._used=0;tracemalloc.start();cold,read=measure(lambda:read_probe(o,n),True);tracemalloc.stop()
    out["read"]={"pin":cold,"metric":read};return out
if __name__=="__main__":
    if len(sys.argv)>1:print(json.dumps(run(sys.argv[1])))
    else:
        group=[]
        for kind in ("strict","persistent","compact"):
            p=subprocess.run([sys.executable,"-m",__package__+".peak",kind],text=True,capture_output=True,check=True)
            x=json.loads(p.stdout);group.append(x);print(json.dumps(x),flush=True)
        assert len({tuple((s["root"],s["atlas_root"],s["generation"])for s in x["steps"])for x in group})==1
        assert len({x["read"]["pin"]for x in group})==1
