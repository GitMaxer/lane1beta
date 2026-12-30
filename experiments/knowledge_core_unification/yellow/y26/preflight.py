"""Actual Q8 to hippocampal replay provenance preflight; no sleep writes."""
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
from pilot_scope import capture_bank
from fresh_source_alias_capture import tensor
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(3407,3433)
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded preflight owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat and core.external_sleep_phase_fn.__self__ is owner,"actual composed sleep callback owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:2];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");training={};writes={}
        def log(r):
            if r["stage"]=="native_pair_credit":
                sid=r["lesson_id"].split("-",2)[2];training[sid]=dict(pair_id=r["pair_id"],actual=r["actual"])
            if r["stage"]=="relation_ca3_write":writes[r["source"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log)
        emit(dict(stage="start",seed=a.seed,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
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
        h=core.life.hippo
        # Actual dual hippocampus owns the episode bank on its native trisinaptic circuit.
        bank=h.episodic if hasattr(h,"episodic") else h
        req(hasattr(bank,"episodes"),"actual native episode owner")
        pin=nr.digest(core);trace=tb.trace_digest(writer.ro);side=writer._digest_rows()
        emit(dict(stage="acquired_bank",owner=pin,trace_digest=trace,sidecar=side,attractors=tensor(writer.ro.w_ca3_attractors),trace=tensor(writer.ro.w_episode_trace),lengths=tensor(writer.ro.w_episode_trace_len),min_resonance=writer.ro.apical_min_resonance,bank_digest=capture_bank(writer.ro).digest(),physical_clock=core.chemistry.tick))
        validator=Provenance(writer,bank,training);count={};resolved=[]
        for i,e in enumerate(bank.episodes):
            status,p=validator.pin(e);count[status]=count.get(status,0)+1
            r=dict(stage="payload",episode_index=i,status=status)
            if p is not None:
                qualification,_=validator.qualify(p.payload);r.update(qualification=qualification,**validator.geometry(p.payload,p));resolved.append(p)
                req(qualification=="qualified_current_source","fresh actual payload source qualification")
            else:
                x=e[5]if len(e)>5 else None
                if isinstance(x,dict):r.update(native_key=x.get("key"),actual_target=x.get("target_ids"),credit=x.get("learning_receipt"),query_shape=list(x["query"].shape)if hasattr(x.get("query"),"shape")else None,query=tensor(x["query"])if isinstance(x.get("query"),torch.Tensor)else None)
            emit(r)
        validator.seal()
        req(nr.digest(core)==pin and tb.trace_digest(writer.ro)==trace and writer._digest_rows()==side and not writer.fact_registry._issued,"inspection read-only owner/trace")
        # Hard negative: a clone with equal fields lacks identity; no current permission.
        if resolved:
            p=resolved[0];req(validator.qualify(dict(p.payload))[0]=="unissued_payload","forged identical copy denied")
            req(validator.pin(p.episode)[0]=="sealed_acquisition","no re-pin after acquisition")
            prefix=p.payload["learning_receipt"]["prefix_ids"];old=prefix[0]
            try:
                prefix[0]=old+1;req(validator.qualify(p.payload)[0]=="changed_actual_payload","nested receipt mutation denied")
            finally:prefix[0]=old
            req(validator.qualify(p.payload)[0]=="qualified_current_source","restored original payload")
            emit(dict(stage="negative_control",clone="unissued_payload",repin="sealed_acquisition",nested_mutation="changed_actual_payload",restored="qualified_current_source"))
            sib=next(x for x in resolved if x.source!=p.source)
            w=writer.leaves[p.source][1];writer.leaf_registry.revoke(w.occurrence_id)
            stale=validator.qualify(p.payload)[0];still=validator.qualify(sib.payload)[0]
            emit(dict(stage="revocation",kind="stored_context",source=p.source,status=stale,sibling=sib.source,sibling_status=still))
            req(stale=="stale_event_row"and still=="qualified_current_source","stored context revoke isolated")
            # Independently revoke one of the original factual witnesses of sibling.
            event=writer.events[sib.source];matches=[f for f in facts if f.context.literal==event.context.literal and f.giver.literal==event.cue.literal]
            req(len(matches)==2,"two actual independent witnesses")
            fr=writer.fact_registry.sources;r=[r for r in fr._occ.values()if r.source_id==matches[0].source_id and r.role=="context"];req(len(r)==1,"actual fact witness context")
            fr.revoke(r[0].occurrence_id);stale=validator.qualify(sib.payload)[0]
            emit(dict(stage="revocation",kind="independent_fact",source=sib.source,status=stale,occurrence=r[0].occurrence_id))
            req(stale=="fact_INSUFFICIENT","fact source revoke denies prior payload")
        req(nr.digest(core)==pin and tb.trace_digest(writer.ro)==trace and writer._digest_rows()==side and not writer.fact_registry._issued,"revocations don't mutate native owner")
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,train_ticks=180,rows=len(writer.rows),captures=writer.fact_bank.counts(),native_episodes=len(bank.episodes),status_counts=count,actual_pinned=len(resolved),native_owner=pin,trace_digest=trace,sidecar=side,phase=core.chemistry.phase,process_s=core.chemistry.process_s,adenosine=core.chemistry.s.ado,ach=core.chemistry.s.ach,wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=200*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
