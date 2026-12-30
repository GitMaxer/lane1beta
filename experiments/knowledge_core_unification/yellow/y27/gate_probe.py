"""Default-physiology natural SWR reachability in a composed Q8 owner.

A fixed source-only sensory stream advances native ticks; no requested sleep,
direct chemistry edits, synthetic callbacks or language apical writes.
Other native physiological/replay operations are not disabled.
"""
import argparse,hashlib,json,random,resource,time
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
from replay_provenance import Provenance
from fresh_source_alias_capture import tensor
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(3461,3491)
BUDGET=4096
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.cortex import spiking_language as sl
    from dataclasses import asdict
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();budget=a.ticks
    def limit():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded physical owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat and core.external_sleep_phase_fn.__self__ is owner,"actual composed callback owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:2];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");training={};writes={}
        def log(r):
            if r["stage"]=="native_pair_credit":training[r["lesson_id"].split("-",2)[2]]=dict(pair_id=r["pair_id"],actual=r["actual"])
            if r["stage"]=="relation_ca3_write":writes[r["source"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log)
        emit(dict(stage="start",seed=a.seed,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],physiology=asdict(core.chemistry.physiology_cfg),sleep_threshold=core.chemistry.cfg.sleep_threshold,physical_budget=budget,execution_permitted=False))
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector;guard=mg.Guard("protect",log)
        def factory(loop,mode,cap=None,eos=50256):
            scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
        scheduled=[mapping[e.source_id]for e in op.schedule(events,1)]
        try:
            with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                orig.train_wave(core,Flat,scheduled,Pair,1,"context",writer,train_ctrl,log,nr,limit)
        finally:guard.detach()
        req(core.chemistry.tick==180 and len(writer.rows)==18 and writer.fact_bank.counts()["events"]==18 and len(training)==len(writes)==18,"actual full two-context acquisition")
        for sid,r in training.items():r["source_ids"]=tuple(writes[sid]["source_ids"])
        life=core.life;bank=life.hippo.episodic
        validator=Provenance(writer,bank,training)
        for i,e in enumerate(bank.episodes):
            status,p=validator.pin(e);req(p is not None and validator.qualify(p.payload)[0]=="qualified_current_source","fresh actual native acquisition payload")
            emit(dict(stage="payload",episode_index=i,status=status,**validator.geometry(p.payload,p)))
        validator.seal();req(len(validator.pins)==18,"all actual stored payloads")
        # Only actual source input BPE, not content labels or generated answers.
        sources=[(r["key"],core.compute_stimulus_vec64(list(r["prompt_ids"])).detach().clone())for r in scheduled]
        emit(dict(stage="sensory_stream",sources=[dict(source=s,vector=tensor(v))for s,v in sources],cadence=5,owner=nr.digest(core),trace_digest=tb.trace_digest(writer.ro),row_digest=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows()))
        chem=core.chemistry;before=chem.tick;original_factory=owner._swr_language_replay_writer
        native_callbacks=[];phase_samples=[];counts={}
        def observing(stats):
            def callback(payload,error):
                status,p=validator.qualify(payload);stats["episodes_seen"]+=1;stats["apical_replay_skipped"]+=1
                counts[status]=counts.get(status,0)+1
                rec=dict(stage="actual_swr_callback",tick=chem.tick,phase=chem.phase,status=status,source=p.source if p else None,row=p.row if p else None,actual_error=float(error),apical_write_permitted=False)
                if p:rec.update(native_resolved=writer.ro.resolve_episode_pole(payload["query"])[0],query_sha=p.query_sha,trace_payload=list(p.target))
                native_callbacks.append(rec);emit(rec)
            return callback
        def snapshot(i):
            e=dict(stage="physiology",elapsed=i,tick=chem.tick,phase=chem.phase,process_s=chem.process_s,ado=chem.s.ado,ach=chem.s.ach,zone_ado=chem.zone_ado.detach().cpu().tolist(),zone_atp=chem.zone_atp.detach().cpu().tolist(),effective_load=list(chem.last_inputs.get("effective_load",[])),vlpo=chem.vlpo,orexin=chem.s.ox,tagged_replays=life.replay_events)
            phase_samples.append(e);emit(e)
        snapshot(0);prev=chem.phase;changes=[];max_ado=float(chem.zone_ado.max());max_pressure=chem.process_s
        loads=np.zeros(core.moe_cortex.n_columns,dtype=np.float64);last_loads=np.zeros_like(loads);overlap=0;nrem=0;awake=0;rem=0
        # The instance factory is the actual composed owner's native callback seam.
        with orig.ar.hook(owner,"_swr_language_replay_writer",observing):
            for i in range(1,budget+1):
                if i%64==0:limit()
                src,x=sources[((i-1)//5)%len(sources)]
                life.tick(core,x,hippocampal_learning_override=False)
                req(chem.tick==before+i,"one actual native physical tick")
                max_ado=max(max_ado,float(chem.zone_ado.max()));max_pressure=max(max_pressure,chem.process_s)
                ll=np.asarray(chem.last_inputs["effective_load"],dtype=np.float64);loads+=ll
                if i>budget-1024:last_loads+=ll
                nrem+=chem.phase=="nrem";awake+=chem.phase=="awake";rem+=chem.phase=="rem"
                if chem.phase=="nrem" and float(chem.zone_ado.max())>=.35 and chem.s.ach<=.4:overlap+=1
                if chem.phase!=prev:
                    rec=dict(stage="phase_transition",elapsed=i,tick=chem.tick,old=prev,new=chem.phase);changes.append(rec);emit(rec);prev=chem.phase
                if i%128==0 or i==budget or (changes and changes[-1]["elapsed"]==i):snapshot(i)
        req(owner._swr_language_replay_writer==original_factory and "_swr_language_replay_writer"not in vars(owner),"instance callback restored")
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,train_ticks=180,physical_ticks=budget,clock=chem.tick,phase=chem.phase,max_zone_ado=max_ado,max_process_s=max_pressure,phase_transitions=changes,actual_swr_callbacks=len(native_callbacks),callback_counts=counts,mean_effective_load=(loads/budget).tolist(),last1024_effective_load=(last_loads/1024).tolist(),phase_ticks=dict(awake=awake,nrem=nrem,rem=rem),diagnostic_nrem_max_zone_overlap=overlap,sleep_report=life.sleep_report,tagged_replays=life.replay_events,rows_before=18,rows_after=int(writer.ro.w_ca3_attractors.shape[0]),trace_digest_after=tb.trace_digest(writer.ro),row_digest_after=capture_bank(writer.ro).digest(),owner_after=nr.digest(core),natural_sleep_requested=False,apical_write_permitted=False,wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--ticks",type=int,choices=(4096,12288),default=4096);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=200*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
