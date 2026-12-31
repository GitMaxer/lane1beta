"""Fresh repeated actual Q8 captures + native training-only margin risk.

No SWR writes or selection changes. Read current W against last actually
scored training ONSET features; held read used only after risk is frozen.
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
from acquisition_ledger import AcquisitionLedger,RepeatedProvenance
from frozen_risk import FrozenMarginBank
from pilot_scope import capture_bank
from fresh_source_alias_capture import tensor
SEEDS=(3557,3581)
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded physical owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat,"actual composed owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:4];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");ledger=AcquisitionLedger();risk=FrozenMarginBank();onsets={};pairs={}
        def log(r):
            ledger.observe(r)
            if r["stage"]=="margin_guard"and r["role"]=="ONSET":onsets[r["lesson_id"]]=r
            if r["stage"]=="native_pair_credit":pairs[r["lesson_id"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log)
        emit(dict(stage="start",seed=a.seed,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        for phase in range(2):
            guard=mg.Guard("protect",log)
            for wave in range(1+3*phase,4+3*phase):
                scheduled=[mapping[e.source_id]for e in op.schedule(events,wave)]
                def factory(loop,mode,cap=None,eos=50256):
                    scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
                ledger.begin(wave,[r["key"]for r in scheduled]);onsets.clear();pairs.clear()
                try:
                    with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                        orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,log,nr,limit)
                finally:guard.detach()
                acq=ledger.finish();req(len(acq)==18,"actual one capture per presentation")
                for lesson,g in onsets.items():risk.observe(g,pairs[lesson])
                req(core.chemistry.tick==180*wave and writer.fact_bank.counts()["events"]==18*wave,"actual fixed acquisition")
                emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts(),acquisitions=[vars(x)for x in acq],feature_bytes=risk.feature_bytes))
        ledger.seal();risk.seal()
        req(len(ledger.records)==108 and len(writer.rows)==36 and writer.fact_bank.counts()["events"]==108,"actual repeated four-context acquisition")
        life=core.life;bank=life.hippo.episodic
        pin=nr.digest(core);trace=tb.trace_digest(writer.ro);side=writer._digest_rows()
        validator=RepeatedProvenance(writer,bank,ledger);prior_payloads={};reasons={};qualified_sources=set()
        for i,e in enumerate(bank.episodes):
            status,p=validator.pin(e);reasons[status]=reasons.get(status,0)+1
            r=dict(stage="payload",episode_index=i,status=status)
            if p is not None:
                qualification,_=validator.qualify(p.payload);g=validator.geometry(p.payload,p);key=p.credit["pair_id"];prior_payloads[key]=g
                r.update(qualification=qualification,**g)
                if qualification=="qualified_current_source":qualified_sources.add(p.source)
            else:
                x=e[5]if len(e)>5 else None
                if isinstance(x,dict):r.update(native_key=x.get("key"),actual_target=x.get("target_ids"),credit=x.get("learning_receipt"))
            emit(r)
        validator.seal()
        req(nr.digest(core)==pin and tb.trace_digest(writer.ro)==trace and writer._digest_rows()==side and not writer.fact_registry._issued,"risk source proof read-only")
        W=core.spiking_language_loop.w_projector
        scores=risk.risk(W,core.spiking_language_loop.token_ids,sorted(qualified_sources))
        candidate=sorted(risk._candidates);cols={t:i for i,t in enumerate(core.spiking_language_loop.token_ids)}
        emit(dict(stage="training_risk",risk=scores,source_count=len(qualified_sources),feature_bytes=risk.feature_bytes,projector_sha=nr.data_sha256(W),candidate_columns=[dict(token=t,weight=tensor(W[:,cols[t]]))for t in candidate],owner=pin,execution_permitted=False))
        # Proof emitted before held evaluation; no held inputs in risk.
        ctrl=ol.OctQuery(core,writer,"fact",emit);held=[mapping[e.source_id]for e in events if e.split=="held_wrapper"]
        post=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"held","fact",ctrl,emit,limit,max_tokens=2)
        old_validator=validator;life=core.life;bank=life.hippo.episodic;validator=RepeatedProvenance(writer,bank,ledger);repinned=0;old_matches=0
        for e in bank.episodes:
            if len(e)>5 and old_validator.qualify(e[5])[0]=="qualified_current_source":old_matches+=1
            status,p=validator.pin(e)
            if p is None:continue
            g=validator.geometry(p.payload,p);req(g==prior_payloads[p.credit["pair_id"]],"exact trusted owner restore lineage")
            emit(dict(stage="repin_payload",**g))
            repinned+=1
        validator.seal()
        emit(dict(stage="trusted_evaluation_repin",old_identity_matches=old_matches,exact_restored_payloads=repinned,prior_pinned=len(prior_payloads),scope_sealed=True,owner=nr.digest(core)))
        req(repinned==len(prior_payloads),"exact all prior actual payloads restored")
        # Same source acquired three times; revoke it and independently test sibling.
        grouped={}
        for p in validator.pins.values():
            if validator.qualify(p.payload)[0]=="qualified_current_source":grouped.setdefault(p.source,[]).append(p)
        groups=[(sid,ps)for sid,ps in sorted(grouped.items())if sum(x.source==sid for x in ledger.records.values())==3]
        req(len(groups)>=2,"actual repeated acquisitions and current native payloads")
        sid,ps=groups[0];sib,others=groups[1]
        source_events=[writer.fact_bank._events[x.event_id]for x in ledger.records.values()if x.source==sid]
        sibling_events=[writer.fact_bank._events[x.event_id]for x in ledger.records.values()if x.source==sib]
        def annotations(events):return [writer.fact_bank._annotation(e.cue,e.annotation_id,e.row)for e in events]
        req(len(source_events)==len(sibling_events)==3 and all(annotations(source_events)+annotations(sibling_events)),"three current actual native capture events per source")
        r=writer.leaves[sid][1];writer.leaf_registry.revoke(r.occurrence_id)
        stale=[validator.qualify(p.payload)[0]for p in ps];sibling=[validator.qualify(p.payload)[0]for p in others]
        sr=annotations(source_events);sb=annotations(sibling_events)
        req(stale==["stale_event_row"]*len(ps)and sibling==["qualified_current_source"]*len(others)and sr==[False]*3 and sb==[True]*3,"one source revoke denies all actual repeated captures and live payloads only")
        emit(dict(stage="revocation",kind="stored_context",source=sid,stale=stale,sibling=sib,sibling_status=sibling,source_events=[e.event_id for e in source_events],sibling_events=[e.event_id for e in sibling_events],source_capture_current=sr,sibling_capture_current=sb,source_live_payloads=len(ps),sibling_live_payloads=len(others)))
        req(nr.digest(core)==pin and tb.trace_digest(writer.ro)==trace and writer._digest_rows()==side and not writer.fact_registry._issued,"trusted owner restored; revocation read-only")
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,train_ticks=1080,rows=len(writer.rows),captures=writer.fact_bank.counts(),native_episodes=len(bank.episodes),pinned=len(prior_payloads),reason_counts=reasons,qualified_source_count=len(qualified_sources),risk_count=len(scores),held_exact=sum(bool(r["exact"])for r in post.values()),native_owner=pin,wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=300*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
