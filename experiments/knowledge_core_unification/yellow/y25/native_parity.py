"""Fresh full-scale Q8 owner, stock acquisition and paired native qualification."""
import argparse, contextlib, hashlib, json, random, resource, time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import margin_guard as mg
import oct_panel as op
import oct_leaf as ol
import recovery_bridge as rb
import trace_bank as tb
from adaptive import AdaptiveQualifier
from pilot_scope import capture_bank

SEEDS=(3371,3389)
FIELDS=("actual","ranks","receipts","events","scoped","owner_after","sidecar_after","clone_sha","exact")

def req(v,m):
    if not v: raise RuntimeError(m)

def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<2700 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded fresh owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        emit(dict(stage="start",seed=a.seed,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=rows,source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
        writer=ol.OctWriter(core,events,facts,"q8");ctrl=ol.OctQuery(core,writer,"fact",emit);train_ctrl=ol.OctQuery(core,writer,"context",emit)
        idx=AdaptiveQualifier(writer.fact_registry)
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        for phase in range(4):
            guard=mg.Guard("protect",emit)
            wave=phase+1
            scheduled=[mapping[e.source_id]for e in op.schedule(events,phase*3+1)]
            def factory(loop,mode,cap=None,eos=50256):
                scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
            try:
                with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                    orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,emit,nr,limit)
            finally:guard.detach()
            req(core.chemistry.tick==180*wave and len(writer.rows)==18*wave and writer.fact_bank.counts()["events"]==18*wave,"actual full contextual row acquisition")
            emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts()))
        pin=nr.digest(core);counts=writer.fact_bank.counts();native=tb.trace_digest(writer.ro);side=writer._digest_rows()
        req(len(writer.fact_registry._obs)==144 and len(writer.fact_registry.sources._occ)==432,"full actual annotated source inventory")
        def evaluated(keys,tag,arm):
            manager=idx.scope()if arm=="adaptive"else contextlib.nullcontext()
            begin=time.perf_counter()
            # Capture full records but perform identical recording on both sides.
            with manager:
                out=orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag+"-"+arm,"fact",ctrl,emit,limit,max_tokens=2)
            elapsed=time.perf_counter()-begin
            req(nr.digest(core)==pin and core.chemistry.tick==720 and writer.fact_bank.counts()==counts and tb.trace_digest(writer.ro)==native and writer._digest_rows()==side and not writer.fact_registry._issued and "_qualify"not in vars(writer.fact_registry) and not idx.active,"owner/trace/permit/scope restored")
            return out,elapsed
        def selected(r):return any(x["stage"]=="relation_selected"and x["authority"]for x in r["scoped"])
        def authority(r):return any(x["stage"]=="relation_apical"and x["trace_status"]=="unique"for x in r["scoped"])
        batch=0
        def pair(keys,tag):
            nonlocal batch
            order=("stock","adaptive")if (batch+SEEDS.index(a.seed))%2==0 else ("adaptive","stock");batch+=1
            out={}
            for arm in order:out[arm]=evaluated(keys,tag,arm)
            b,dt=out["stock"];f,ft=out["adaptive"]
            differences=[(k,field)for k in keys for field in FIELDS if b[k][field]!=f[k][field]]
            emit(dict(stage="parity",tag=tag,keys=keys,comparisons=len(keys)*len(FIELDS),mismatches=differences,order=order,stock_seconds=dt,adaptive_seconds=ft,stock_exact=sum(bool(r["exact"])for r in b.values()),selected=sum(selected(r)for r in b.values()),unique=sum(authority(r)for r in b.values()),actual_owner=pin,trace_digest=native,adaptive_calls=idx.optimized,stock_fallbacks=idx.stock))
            req(not differences,"actual complete native parity mismatch")
            return b
        held=[r["key"]for r in rows if r["split"]=="held_wrapper"]
        neg=[r["key"]for r in rows if r["split"]=="negative"]
        # Four paired blocks with alternating order, matching each evaluation workload.
        for phase in range(4):
            p=pair(held[phase*18:(phase+1)*18],f"held-{phase+1}")
            req(all(selected(r)and authority(r)for r in p.values()),"full acquired Q8 row and unique actual trace authority")
        p=pair(neg,"negative")
        req(not any(selected(r)or authority(r)for r in p.values()),"no unsupported row authority")
        # Validate a current permit across both paths before invalidating it.
        qkey="held-6-0-giver";sibling="held-0-0-giver";a0,b0=writer.receipts[qkey];args=(writer.registry,a0,b0,"partner")
        status,permit=writer.fact_registry.qualify(*args);req(status=="QUALIFIED" and permit and writer.fact_registry.current(permit,*args),"current permit")
        with idx.scope():req(writer.fact_registry.current(permit,*args),"adaptive current permits")
        writer.registry.revoke(b0.occurrence_id)
        req(not writer.fact_registry.current(permit,*args),"stock revoked permit")
        with idx.scope():req(not writer.fact_registry.current(permit,*args),"adaptive revoked permit")
        writer.fact_registry.release(permit)
        emit(dict(stage="revocation",kind="query_context",source=qkey,receipt=b0.occurrence_id,sibling=sibling,registry_epoch=writer.registry.epoch))
        p=pair([qkey,sibling],"query-revoked")
        req(not selected(p[qkey])and not authority(p[qkey])and selected(p[sibling])and authority(p[sibling]),"current-context authority denial only")
        probe="held-7-1-giver";other="held-1-1-giver";leaf=writer.leaves[probe][0]
        matches=[r for r in writer.rows if r.receipt.key==leaf.key];req(len(matches)==1,"actual event row")
        row_source=matches[0].receipt.source_id;ctx=writer.leaves[row_source][1];writer.leaf_registry.revoke(ctx.occurrence_id)
        emit(dict(stage="revocation",kind="stored_context",source=row_source,receipt=ctx.occurrence_id,query=probe,sibling=other,registry_epoch=writer.leaf_registry.epoch))
        p=pair([probe,other],"stored-revoked")
        req(not selected(p[probe])and not authority(p[probe])and selected(p[other])and authority(p[other]),"stored-context authority denial only")
        fr=writer.fact_registry.sources;recs=[r for r in fr._occ.values()if r.source_id=="Q8-fact-east archive-2-0" and r.role=="context"]
        req(len(recs)==1,"exact independent fact source");fr.revoke(recs[0].occurrence_id)
        emit(dict(stage="revocation",kind="independent_fact_context",source=recs[0].source_id,receipt=recs[0].occurrence_id,query="held-1-2-giver",sibling="held-0-2-giver"))
        p=pair(["held-1-2-giver","held-0-2-giver"],"fact-revoked")
        # Row selection uses stable context authority separately; only fact trace
        # must abstain. A raw nearest row is never evidence of a current fact.
        req(not authority(p["held-1-2-giver"])and authority(p["held-0-2-giver"]),"independent fact proof revoke denies trace only")
        req(idx.optimized>0 and idx.stock==0,"actual large source adaptive dispatch")
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,regime="q8",geometry_version=ol.VERSION,train_ticks=720,final_owner=pin,rows=len(writer.rows),captures=counts,index_rebuilds=idx.index.rebuilds,index_probes=idx.index.probes,index_examined=idx.index.examined,adaptive_calls=idx.optimized,stock_fallbacks=idx.stock,qualifier_source_pin=idx.index.source_pin,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=700*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
