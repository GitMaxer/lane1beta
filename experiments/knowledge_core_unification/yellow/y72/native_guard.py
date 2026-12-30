"""Source-qualified native train+read symmetric population attenuation.

No sleep claim, held-target selection, external W fit, or inference override.
"""
import argparse,copy,hashlib,json,random,resource,time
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
from acquisition_ledger import AcquisitionLedger,RepeatedProvenance
from frozen_risk import FrozenMarginBank
from pilot_scope import capture_bank
from fresh_source_alias_capture import tensor
from projector_capture import pack_chunk
from population_gain import GatedPopulationGain
from guard import Guard
from probe_recovery import recover_actual_probe
from projector_guard import sha
SEEDS=(3847,3851)
ARMS=("stock","slab","ray","dose")
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded physical owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat,"actual composed owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:8];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper") or e.split=="negative");facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");ledger=AcquisitionLedger();risk=FrozenMarginBank();onsets={};pairs={};history={}
        def log(r):
            ledger.observe(r)
            if r["stage"]=="margin_guard"and r["role"]=="ONSET":onsets[r["lesson_id"]]=r;history[r["lesson_id"].split("-",2)[2]]=r
            if r["stage"]=="native_pair_credit":pairs[r["lesson_id"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log);ctrl=ol.OctQuery(core,writer,"fact",emit)
        gain_value=1.
        hooker=GatedPopulationGain(writer,train_ctrl,ctrl,core.spiking_language_loop,gain_value,emit)
        emit(dict(stage="gain_protocol",gain=gain_value,phases="ONSET-only actual source current",execution_permitted=False))
        emit(dict(stage="start",seed=a.seed,arm=a.arm,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        def train(wave,scheduled,guard):
            oldtick=core.chemistry.tick
            def factory(loop,mode,cap=None,eos=50256):
                scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
            ledger.begin(wave,[r["key"]for r in scheduled]);onsets.clear();pairs.clear()
            try:
                with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                    orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,log,nr,limit)
            finally:guard.detach()
            acq=ledger.finish();req(len(acq)==len(scheduled),"actual one capture per presentation")
            for lesson,g in onsets.items():risk.observe(g,pairs[lesson])
            req(core.chemistry.tick==oldtick+10*len(scheduled) and writer.fact_bank.counts()["events"]==len(ledger.records),"actual fixed acquisition")
            emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts(),acquisitions=[vars(x)for x in acq],feature_bytes=risk.feature_bytes,projector_sha=nr.data_sha256(core.spiking_language_loop.w_projector)))
        def panel(key,range_contexts):
            rs=[mapping[e.source_id]for e in events if e.split=="held_wrapper"and e.context.literal in range_contexts]
            return orig.panel(core,Flat,rs,ids,nr,observe,GenerationCase,score_raw,key,"fact",ctrl,emit,limit,max_tokens=2)
        loop=core.spiking_language_loop
        with orig.ar.hook(loop,"cortical_features",hooker.features),orig.ar.hook(loop,"decoder_input",hooker.decoder):
            phases=[];lastpanel={};acquired={};panels={}
            for phase in range(4):
                probes={}
                if phase:
                    snapshot=copy.deepcopy(ledger);snapshot.seal()
                    def qualify():
                        bank=core.life.hippo.episodic;v=RepeatedProvenance(writer,bank,snapshot);current={}
                        for ep in bank.episodes:
                            status,pin=v.pin(ep)
                            if pin is not None and v.qualify(pin.payload)[0]=="qualified_current_source":current[pin.source]=pin
                        v.seal();return current
                    qualified=qualify();req(len(qualified)==18*phase,"all real prior source acquisitions")
                    wp=nr.data_sha256(loop.w_projector)
                    for sid,pin in sorted(qualified.items()):
                        acq=ledger.records[pin.payload["learning_receipt"]["pair_id"]]
                        outcome=recover_actual_probe(core,Flat,mapping[sid],phase+1,acq,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
                        if outcome is None:
                            # No synthetic feature: last genuinely scored source ONSET only.
                            r=history.get(sid);req(r is not None and r["target"]==pin.target[0],"actual historical ONSET fallback absent")
                            import base64
                            b=base64.b64decode(r["feature"]["b64"],validate=True)
                            req(hashlib.sha256(b).hexdigest()==r["feature"]["sha256"],"original historical feature")
                            x=np.frombuffer(b,dtype=np.float32).astype(np.float64);rc=dict(feature=r["feature"]);kind="historical_scored_ONSET"
                        else:x,rc=outcome;kind="actual_current_training_probe"
                        probes[sid]=dict(x=x,target=pin.target[0],row=pin.row,feature_sha=rc["feature"]["sha256"],kind=kind)
                        emit(dict(stage="all_rival_probe",phase=phase+1,source=sid,target=pin.target[0],row=pin.row,pair_id=pin.payload["learning_receipt"]["pair_id"],feature=rc["feature"],kind=kind,execution_permitted=False))
                    req(set(qualify())==set(qualified) and nr.data_sha256(loop.w_projector)==wp,"trusted restored actual source inventory")
                    if phase==1:
                        W=loop.w_projector;emit(dict(stage="projector_chain_anchor",phase=2,weight_sha=sha(W),logical_sha=wp,shape=list(W.shape),execution_permitted=False))
                        for lo in range(0,50257,4096):emit(dict(stage="full_projector_chunk",left=lo,right=min(lo+4096,50257),weight=pack_chunk(W[:,lo:lo+4096],lo,min(lo+4096,50257)),execution_permitted=False))
                guard=Guard(a.arm,log,writer,probes,phase+1)
                for wave in range(1+3*phase,4+3*phase):train(wave,[mapping[e.source_id]for e in op.schedule(events,wave)],guard)
                current=panel(f"phase-{phase+1}",contexts[:2*(phase+1)])
                old=list(lastpanel);new=[k for k in current if k not in lastpanel]
                acquired.update({k:bool(current[k]["exact"])for k in new})
                m=dict(phase=phase+1,exact=sum(bool(r["exact"])for r in current.values()),old=sum(bool(current[k]["exact"])for k in old),new=sum(bool(current[k]["exact"])for k in new),retained_prior=sum(bool(lastpanel[k]["exact"]and current[k]["exact"])for k in old),original_acquired=sum(acquired.values()),original_retained=sum(bool(acquired[k]and current[k]["exact"])for k in current),eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in current.values()),learned_EOS=sum(bool(r["actual"]["learned_eos"])for r in current.values()))
                phases.append(m);panels[phase+1]=current;emit(dict(stage="phase_result",**m,clock=core.chemistry.tick,owner=nr.digest(core)));lastpanel=current
            req(core.chemistry.tick==2160 and len(ledger.records)==216 and len(writer.rows)==72,"actual matched native acquisition")
            held=[mapping[e.source_id]for e in events if e.split=="held_wrapper"];neg=[mapping[e.source_id]for e in events if e.split=="negative"]
            noauth=orig.panel(core,Flat,neg,ids,nr,observe,GenerationCase,score_raw,"negative","fact",ctrl,emit,limit,max_tokens=2)
            revoked=held[0]["key"];receipt=writer.receipts[revoked][1];writer.registry.revoke(receipt.occurrence_id)
            emit(dict(stage="revocation",kind="query_context",source=revoked,receipt=receipt.occurrence_id))
            rejected=orig.panel(core,Flat,[mapping[revoked]],ids,nr,observe,GenerationCase,score_raw,"revoked","fact",ctrl,emit,limit,max_tokens=2)
            req(all(not any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"])for r in (*noauth.values(),*rejected.values())),"negative and revoked native authority")
        req("cortical_features"not in vars(loop)and "decoder_input"not in vars(loop),"source gain hook restored")
        ledger.seal();risk.seal()
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,gain=gain_value,train_ticks=2160,rows=len(writer.rows),captures=writer.fact_bank.counts(),phases=phases,metrics=phases[-1],final_owner=nr.digest(core),wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=900*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,arm=a.arm,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
