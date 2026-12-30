"""Five sequential two-context phases, actual native Q8 conditional frame."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import margin_guard as mg
import frame_panel as op
import frame_leaf as ol
import recovery_bridge as rb
from pilot_scope import capture_bank

def req(x,m):
    if not x:raise RuntimeError(m)

def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded fresh owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        held=[r for r in rows if r["split"]=="held_wrapper"];neg=[r for r in rows if r["split"]=="negative"]
        initial=nr.digest(core)
        emit(dict(stage="start",seed=a.seed,regime=a.guard,geometry_version=ol.VERSION,owner=initial,source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=rows,source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context)) for f in facts],execution_permitted=False))
        writer=ol.FrameWriter(core,events,facts,a.guard);ctrl=ol.FrameQuery(core,writer,"fact",emit);train_ctrl=ol.FrameQuery(core,writer,"context",emit)
        def panel(rows,tag,mode="fact"):
            before=writer.descriptor_digest();out=orig.panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,None if mode=="stock"else ctrl,emit,limit,max_tokens=2);req(writer.descriptor_digest()==before,"no descriptor mutation during read");return out
        baseline=panel(held if a.waves==3 else held[:4],"stock-initial","stock")
        ah,body=orig.anchor(core,rows,[e.declare()for e in events],baseline,nr,a.seed)
        emit(dict(stage="initial_anchor",sha256=ah,body=body))
        req(nr.digest(core)==initial and core.chemistry.tick==0,"pristine owner")
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        post={};future={};phases=[]
        def keys(c0,c1):return [f"held-{c}-{i}-giver" for c in range(c0,c1)for i in range(11)]
        def authority(r):return any(x["stage"]=="relation_apical" and x["trace_status"]=="unique"for x in r["scoped"])
        def selected(r):return any(x["stage"]=="relation_selected"and x["authority"]for x in r["scoped"])
        def exact(p,ks):return sum(p[k]["exact"]for k in ks)
        for phase in range(5):
            guard=mg.Guard("protect",emit)
            for j in range(a.waves):
                wave=phase*a.waves+j+1;cursor=phase*3+j+1
                scheduled=[mapping[e.source_id]for e in op.schedule(events,cursor)]
                def factory(loop,mode,cap=None,eos=50256):
                    scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
                try:
                    with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                        orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,emit,nr,limit)
                finally:guard.detach()
                req(core.chemistry.tick==220*wave,"fixed Q8 native training clock")
                emit(dict(stage="wave_anchor",wave=wave,schedule_cursor=cursor,descriptors=writer.descriptor_digest(),descriptor_count=len(writer.descriptors),owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts()))
            tag=f"phase-{phase+1}";counts=writer.fact_bank.counts();owner=nr.digest(core)
            req(counts["events"]==22*a.waves*(phase+1) and not counts["quarantined"] and len(writer.rows)==22*(phase+1),"actual acquired contextual rows/captures")
            acquired=keys(0,2*(phase+1));prior=keys(0,2*phase);new=keys(2*phase,2*(phase+1))
            p=panel([mapping[k]for k in acquired],tag);post[tag]=p
            old=post.get(f"phase-{phase}",{})
            row=dict(phase=phase+1,prior_exact=exact(old,prior),retained=sum(old[k]["exact"]and p[k]["exact"]for k in prior),old_after=exact(p,prior),new_after=exact(p,new),all_after=exact(p,acquired),possible=len(acquired),complete_sets=sum(all(p[f"held-{c}-{i}-giver"]["exact"]for c in range(2*(phase+1)))for i in range(11)),per_context=[exact(p,keys(c,c+1))for c in range(2*(phase+1))])
            phases.append(row)
            if phase<4:
                fkeys=[f"held-{c}-0-giver" for c in (2*(phase+1),2*(phase+1)+1)]
                f=panel([mapping[k]for k in fkeys],f"future-{phase+1}");future[tag]=f
                req(not any(authority(r)or selected(r)for r in f.values()),"unacquired future event leaves deny native authority")
            req(nr.digest(core)==owner and writer.fact_bank.counts()==counts,"exact read-only owner and trace state")
            emit(dict(stage="phase_result",tag=tag,owner=owner,clock=core.chemistry.tick,rows=len(writer.rows),captures=counts,metrics=row,future_exact=exact(future[tag],list(future[tag]))if tag in future else None))
        bad=panel(neg,"negative")
        req(not any(authority(r)or selected(r)for r in bad.values()),"unknown eleventh and unsupported sources receive no leaf/trace authority")
        qkey="held-8-0-giver";sibling="held-0-0-giver";r=writer.receipts[qkey][1];writer.registry.revoke(r.occurrence_id)
        emit(dict(stage="revocation",kind="query_context",source=qkey,receipt=r.occurrence_id,sibling=sibling,registry_epoch=writer.registry.epoch))
        p=panel([mapping[qkey],mapping[sibling]],"query-revoked")
        req(not selected(p[qkey])and not authority(p[qkey]),"current context revoke denies native row/trace")
        probe="held-9-1-giver";other="held-1-1-giver";leaf=writer.leaves[probe][0]
        matches=[r for r in writer.rows if r.receipt.key==leaf.key];req(len(matches)==1,"actual event row")
        row_source=matches[0].receipt.source_id;ctx=writer.leaves[row_source][1];writer.leaf_registry.revoke(ctx.occurrence_id)
        emit(dict(stage="revocation",kind="stored_context",source=row_source,receipt=ctx.occurrence_id,query=probe,sibling=other,registry_epoch=writer.leaf_registry.epoch))
        p=panel([mapping[probe],mapping[other]],"stored-revoked")
        req(not selected(p[probe])and not authority(p[probe]),"stored context revoke denies native row/trace")
        req(nr.digest(core)==owner and writer.fact_bank.counts()==counts,"revocation preserves native memory")
        final=post["phase-5"]
        acquired_retained=sum(post[f"phase-{c//2+1}"][k]["exact"]and final[k]["exact"]for c in range(10)for k in keys(c,c+1))
        acquired_original=sum(exact(post[f"phase-{c//2+1}"],keys(c,c+1))for c in range(10))
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,regime=a.guard,geometry_version=ol.VERSION,baseline_exact=sum(r["exact"]for r in baseline.values()),initial_eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in baseline.values()),phases=phases,original_acquired_exact=acquired_original,original_acquired_retained=acquired_retained,final_exact=phases[-1]["all_after"],ten_context_sets=phases[-1]["complete_sets"],train_ticks=1100*a.waves,final_owner=owner,rows=len(writer.rows),captures=counts,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,descriptor_count=len(writer.descriptors),descriptor_digest=writer.descriptor_digest(),waves_per_phase=a.waves,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=op.SEEDS,required=True);p.add_argument("--guard",choices=ol.MODES,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--waves",type=int,choices=(1,3),default=1);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=700*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,regime=a.guard,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
