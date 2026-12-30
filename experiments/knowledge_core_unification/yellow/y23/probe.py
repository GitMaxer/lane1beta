"""Prospective sequential two-plus-two context acquisition on one live owner."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import margin_guard as mg
import quad_panel as qp
import quad_leaf as ql
import recovery_bridge as rb
import rival_guard as rg
from pilot_scope import capture_bank

def req(x,m):
    if not x:raise RuntimeError(m)

def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ql.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<2100 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded fresh owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=qp.queries();facts=qp.facts();rows=qp.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        held=[r for r in rows if r["split"]=="held_wrapper"];neg=[r for r in rows if r["split"]=="negative"]
        initial=nr.digest(core)
        emit(dict(stage="start",seed=a.seed,regime=a.guard,credit_arm=a.credit,owner=initial,source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=rows,source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context)) for f in facts],execution_permitted=False))
        writer=ql.QuadWriter(core,events,facts,a.guard);ctrl=ql.QuadQuery(core,writer,"fact",emit);train_ctrl=ql.QuadQuery(core,writer,"context",emit)
        def panel(rows,tag,mode="fact"):
            return orig.panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,None if mode=="stock"else ctrl,emit,limit,max_tokens=2)
        baseline=panel(held,"stock-initial","stock")
        ah,body=orig.anchor(core,rows,[e.declare()for e in events],baseline,nr,a.seed)
        emit(dict(stage="initial_anchor",sha256=ah,body=body))
        req(nr.digest(core)==initial and core.chemistry.tick==0,"pristine owner")
        # No outcome-based seed dropping. Record initially correct/eventless cases.
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        post={}
        old_A=None
        for phase in range(2):
            # Identical local STOP guard reset across arms at phase boundary.
            # No A read/features or A lessons supplied to B guard.
            guard=mg.Guard("protect",emit) if phase==0 else rg.RivalGuard(a.credit,emit,old_A)
            for wave in range(1+3*phase,4+3*phase):
                scheduled=[mapping[e.source_id]for e in qp.schedule(events,wave)]
                def factory(loop,mode,cap=None,eos=50256):
                    scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
                try:
                    with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                        orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,emit,nr,limit)
                finally:guard.detach()
                req(core.chemistry.tick==200*wave,"fixed actual native training clock")
                emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts()))
            if phase==0:old_A=rg.FrozenBank(writer,guard.bank)
            tag=("post-A","post-B")[phase]
            counts=writer.fact_bank.counts();owner=nr.digest(core)
            req(counts["events"]==60*(phase+1) and not counts["quarantined"],"exact acquired native fact captures")
            post[tag]=panel(held,tag)
            req(nr.digest(core)==owner and writer.fact_bank.counts()==counts,"exact read-only owner and trace state")
        def authority(r):return any(x["stage"]=="relation_apical" and x["trace_status"]=="unique"for x in r["scoped"])
        def selected(r):return any(x["stage"]=="relation_selected"and x["authority"]for x in r["scoped"])
        if a.guard!="stable":req(not any(authority(r)or selected(r)for k,r in post["post-A"].items()if int(k.split("-")[1])>=2),"no B native leaf before actual B exposure")
        bad=panel(neg,"negative")
        req(not any(authority(r)or selected(r)for r in bad.values()),"unknown fifth and unsupported sources receive no leaf/trace authority")
        qkey="held-2-0-giver";sibling="held-0-0-giver";r=writer.receipts[qkey][1];writer.registry.revoke(r.occurrence_id)
        emit(dict(stage="revocation",kind="query_context",source=qkey,receipt=r.occurrence_id,sibling=sibling,registry_epoch=writer.registry.epoch))
        p=panel([mapping[qkey],mapping[sibling]],"query-revoked")
        req(not selected(p[qkey])and not authority(p[qkey]),"current context revoke denies native row/trace")
        probe="held-3-1-giver";other="held-1-1-giver";leaf=writer.leaves[probe][0]
        matches=[r for r in writer.rows if r.receipt.key==leaf.key];req(len(matches)==1,"actual event row")
        row_source=matches[0].receipt.source_id;ctx=writer.leaves[row_source][1];writer.leaf_registry.revoke(ctx.occurrence_id)
        emit(dict(stage="revocation",kind="stored_context",source=row_source,receipt=ctx.occurrence_id,query=probe,sibling=other,registry_epoch=writer.leaf_registry.epoch))
        p=panel([mapping[probe],mapping[other]],"stored-revoked")
        req(not selected(p[probe])and not authority(p[probe]),"stored context revoke denies native row/trace")
        req(nr.digest(core)==owner and writer.fact_bank.counts()==counts,"revocation preserves native memory")
        keys=lambda a,b:[f"held-{c}-{i}-giver" for c in range(a,b) for i in range(5)]
        A,B=keys(0,2),keys(2,4);pre=post["post-A"];final=post["post-B"]
        exact=lambda p,ks:sum(p[k]["exact"]for k in ks)
        pairs=lambda p,a,b:sum(all(p[f"held-{c}-{i}-giver"]["exact"]for c in range(a,b))for i in range(5))
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,regime=a.guard,credit_arm=a.credit,baseline_exact=exact(baseline,A+B),initial_eventful=sum(bool(r["ranks"] and r["ranks"][0]["eventful"])for r in baseline.values()),A_exact=exact(pre,A),A_pairs=pairs(pre,0,2),B_before=exact(pre,B),retained=sum(pre[k]["exact"]and final[k]["exact"]for k in A),A_after=exact(final,A),B_after=exact(final,B),A_pairs_after=pairs(final,0,2),B_pairs_after=pairs(final,2,4),four_context_sets=pairs(final,0,4),train_ticks=1200,final_owner=owner,rows=len(writer.rows),captures=counts,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=rg.SEEDS,required=True);p.add_argument("--guard",choices=("q4",),default="q4");p.add_argument("--credit",choices=rg.ARMS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=500*1024**2,"raw evidence cap");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,regime=a.guard,credit_arm=a.credit,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
