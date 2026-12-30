"""Natural native SWR window selection and actual postwake rehearsal debt.

A fixed source-only sensory stream advances native ticks; no requested sleep,
direct chemistry edits or synthetic callbacks. Source-scoped native apical writes only.
Other native physiological/replay operations are not disabled.
"""
import argparse,base64,hashlib,json,random,resource,time,inspect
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
from projector_capture import pack_chunk
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256
from selection import margins
from window_policy import propose
from gate import evaluate
from probe_recovery import recover_actual_probe
from types import SimpleNamespace
from ziwago.memory.hippocampus import _swr_window,valid_language_replay_payload
from apical_receipt import capture
from sparse_source_bank import SparseSourceBank
from read_modes import compare,chunks
SEEDS=(3491,3511)
ARMS=("apical_sensory",)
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
    start=time.monotonic();budget=18432;cal=json.load(a.calibration.open());selection_mode="risk"
    def limit():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded physical owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat and core.external_sleep_phase_fn.__self__ is owner,"actual composed callback owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:2];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");training={};writes={};history={};last=[None]
        def log(r):
            if r["stage"]=="relation_token_result":last[0]=r
            if r["stage"]=="margin_guard":
                sid=r["lesson_id"].split("-",2)[2];pos=0 if r["role"]=="ONSET"else 1
                prev=last[0];req(prev["source"]==sid and prev["pos"]==pos and prev["eventful"],"actual scored source position")
                raw=base64.b64decode(prev["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==prev["score_f32_sha256"],"actual score SHA")
                e=-torch.softmax(torch.from_numpy(np.frombuffer(raw,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
                req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"actual native CE error")
                def decode(f):
                    v=base64.b64decode(f["b64"],validate=True);req(hashlib.sha256(v).hexdigest()==f["sha256"],"actual feature SHA")
                    return np.frombuffer(v,dtype=np.float32).astype(np.float64)
                history.setdefault(sid,{})[pos]=(decode(r["feature"]),decode(r["projected"]),e.numpy().copy(),r["gain"],r["target"])
            if r["stage"]=="native_pair_credit":training[r["lesson_id"].split("-",2)[2]]=dict(pair_id=r["pair_id"],actual=r["actual"])
            if r["stage"]=="relation_ca3_write":writes[r["source"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log)
        emit(dict(stage="start",seed=a.seed,regime="q8",arm=a.arm,geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],physiology=asdict(core.chemistry.physiology_cfg),sleep_threshold=core.chemistry.cfg.sleep_threshold,physical_budget=budget,calibration=cal,execution_permitted=False))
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
        validator=Provenance(writer,bank,training);prior_payloads={}
        for i,e in enumerate(bank.episodes):
            status,p=validator.pin(e);req(p is not None and validator.qualify(p.payload)[0]=="qualified_current_source","fresh actual native acquisition payload")
            g=validator.geometry(p.payload,p);prior_payloads[p.source]=g
            emit(dict(stage="payload",episode_index=i,status=status,**g))
        validator.seal();req(len(validator.pins)==18,"all actual stored payloads")
        sourceids=sorted(training);req(set(sourceids)==set(history)and all(0 in v and set(v)<={0,1}for v in history.values()),"actual source inventory with scored ONSET")
        history_missing=[]
        for sid in sourceids:
            for pos in (0,1):
                if pos not in history[sid]:
                    r=training[sid]["actual"][pos]
                    req(pos==1 and r["target_position"]==pos and r["loss_status"]=="eventless" and not r["mesh_event_available"],"explicit actual absent historical STOP credit")
                    history_missing.append(dict(source=sid,position=pos,pair_id=training[sid]["pair_id"],loss_status=r["loss_status"],mesh_event_available=r["mesh_event_available"]))
        emit(dict(stage="historical_position_inventory",source_count=len(sourceids),scored_positions=sum(len(v)for v in history.values()),missing=history_missing,execution_permitted=False))
        W=core.spiking_language_loop.w_projector;vids=core.spiking_language_loop.token_ids;cols={t:i for i,t in enumerate(vids)}
        cand=sorted({history[s][0][4]for s in sourceids}|{50256});X=np.stack([history[s][0][0]for s in sourceids]);M=W.detach()[:,[cols[t]for t in cand]].double().numpy();S=X@M
        yy=np.array([cand.index(history[s][0][4])for s in sourceids]);R=np.logaddexp(0.,-margins(S,yy));D=np.stack([sum(g*np.outer(X@z,e[[cols[t]for t in cand]].astype(np.float64))for _,z,e,g,_ in history[s].values())for s in sourceids])
        emit(dict(stage="utility_frozen",sources=sourceids,candidate_columns=[dict(token=t,weight=tensor(W[:,cols[t]]))for t in cand],risk=R.tolist(),execution_permitted=False,projector_sha=nr.data_sha256(W)))
        ctrl=ol.OctQuery(core,writer,"fact",emit);held=[mapping[e.source_id]for e in events if e.split=="held_wrapper"]
        pre=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"pre","fact",ctrl,emit,limit,max_tokens=2)
        # Native read-only evaluation restores the owner from a trusted runtime
        # snapshot, and may replace episode/payload objects even when all native
        # state hashes are identical. Original object pins must not authorize
        # arbitrary equal-field copies. Rebind once to the actual live bank
        # only at this exact trusted boundary, validating every prior receipt.
        old_validator=validator;life=core.life;bank=life.hippo.episodic
        validator=Provenance(writer,bank,training);old_matches=0;repinned=0
        for e in bank.episodes:
            if len(e)>5 and old_validator.qualify(e[5])[0]=="qualified_current_source":old_matches+=1
            status,p=validator.pin(e);req(p is not None and validator.qualify(p.payload)[0]=="qualified_current_source","live restored native owner payload")
            g=validator.geometry(p.payload,p);req(g==prior_payloads[p.source],"exact restored prior native payload receipt")
            repinned+=1
        validator.seal();req(repinned==18 and len(validator.pins)==18,"complete live owner repin")
        emit(dict(stage="trusted_evaluation_repin",old_identity_matches=old_matches,exact_restored_payloads=repinned,scope_sealed=True,owner=nr.digest(core)))
        # Only actual source input BPE, not content labels or generated answers.
        sources=[(r["key"],core.compute_stimulus_vec64(list(r["prompt_ids"])).detach().clone())for r in scheduled]
        emit(dict(stage="sensory_stream",sources=[dict(source=s,vector=tensor(v))for s,v in sources],cadence=5,owner=nr.digest(core),trace_digest=tb.trace_digest(writer.ro),row_digest=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows()))
        chem=core.chemistry;before=chem.tick;original_factory=owner._swr_language_replay_writer
        previous=asdict(chem.physiology_cfg);req(previous["sleep_recovery_multiplier"]==cal["default_recovery"],"exact default acquisition physiology")
        def chemistry_state():return data_sha256(dict(tick=chem.tick,phase=chem.phase,pressure=chem.process_s,zone_ado=chem.zone_ado,zone_atp=chem.zone_atp,transmitters=dict(vars(chem.s)),vlpo=chem.vlpo))
        state_before=chemistry_state()
        chem.physiology_cfg.sleep_recovery_multiplier=float(cal["calibrated_recovery"])
        current=asdict(chem.physiology_cfg);req([k for k in previous if previous[k]!=current[k]]==["sleep_recovery_multiplier"],"one explicit model parameter changed")
        state_after=chemistry_state();req(state_before==state_after,"no direct chemistry-state change")
        emit(dict(stage="calibration_applied",tick=before,previous=previous,current=current,chemistry_state_unchanged=True,chemistry_before=state_before,chemistry_after=state_after,physiology_version="sleep-recovery-calibration-v1"))
        native_callbacks=[];phase_samples=[];counts={}
        sparse=SparseSourceBank(writer.ro.w_swr_dend_out,writer.ro.col_to_tok)
        base_rows=torch.nonzero((sparse.base!=0).any(1),as_tuple=False).flatten()
        emit(dict(stage="sparse_source_base",shape=list(sparse.base.shape),vocab=list(sparse.vocab),rows=base_rows.tolist(),values=chunks(sparse.base.index_select(0,base_rows)),weight_sha=sparse.last,execution_permitted=False))
        def observing(stats):
            native_writer=original_factory(stats)
            def callback(payload,error):
                status,p=validator.qualify(payload);candidate=validator.pins.get(id(payload))
                resolved,resonance=writer.ro.resolve_episode_pole(payload["query"]) if p else (None,0.)
                eligible=p is not None and resolved==p.row
                allowed=bool(eligible and float(resonance)>=float(writer.ro.apical_min_resonance) and valid_language_replay_payload(payload) and tuple(payload["target_ids"])==tuple(p.target) and writer.ro.episode_trace_status(p.row)=="unique" and tuple(writer.ro.episode_trace(p.row))==tuple(p.target))
                req(allowed,"actual source/row/trace native replay permission")
                counts[status]=counts.get(status,0)+1
                trace_before=tb.trace_digest(writer.ro);w_before=data_sha256(writer.ro.w_swr_dend_out);before_updates=stats["apical_replay_updates"]
                registrations=[]
                if allowed:
                    old_register=writer.ro.register_episode_trace
                    def register(row,ids):
                        req(row==p.row and tuple(ids)==p.target,"native replay registration scope")
                        registrations.append(row);return old_register(row,ids)
                    ro=writer.ro;vocab=list(ro.col_to_tok);base_before=data_sha256(ro.w_dend_out);core_before=data_sha256(ro.w_core_dend_out);sll_before=data_sha256(core.spiking_language_loop.w_projector);feedback_before=bool(core.apical_feedback_enabled)
                    local_before=ro.w_swr_dend_out.detach().clone()
                    observe_local,updates=capture(ro,p,emit,ro._apply_local_update,chem.tick)
                    with orig.ar.hook(ro,"register_episode_trace",register),orig.ar.hook(ro,"_apply_local_update",observe_local):native_writer(payload,error)
                    req(validator.qualify(payload)[0]=="qualified_current_source"and tb.trace_digest(ro)==trace_before and list(ro.col_to_tok)==vocab and data_sha256(ro.w_dend_out)==base_before and data_sha256(ro.w_core_dend_out)==core_before and data_sha256(core.spiking_language_loop.w_projector)==sll_before,"current actual source/trace and isolated apical update")
                    req(len(updates)==stats["apical_replay_updates"]-before_updates==len(p.target) and registrations==[p.row] and core.apical_feedback_enabled,"actual native scoped replay positions and feedback")
                    ix,bv,av=sparse.append(p.row,local_before,ro.w_swr_dend_out)
                    emit(dict(stage="sparse_source_delta",source=p.source,row=p.row,tick=chem.tick,rows=ix.tolist(),before=chunks(bv),after=chunks(av),w_before=w_before,w_after=sparse.last,execution_permitted=False))
                    emit(dict(stage="apical_isolation",source=p.source,row=p.row,tick=chem.tick,base_before=base_before,base_after=data_sha256(ro.w_dend_out),core_before=core_before,core_after=data_sha256(ro.w_core_dend_out),sll_before=sll_before,sll_after=data_sha256(core.spiking_language_loop.w_projector),registered=registrations,feedback_before=feedback_before,feedback_after=bool(core.apical_feedback_enabled),vocabulary_unchanged=True,execution_permitted=False))
                else:stats["episodes_seen"]+=1;stats["apical_replay_skipped"]+=1
                rec=dict(stage="actual_swr_callback",tick=chem.tick,phase=chem.phase,status=status,source=candidate.source if candidate else None,row=candidate.row if candidate else None,actual_error=float(error),apical_write_permitted=allowed,native_resolved=resolved,resonance=float(resonance),min_resonance=float(writer.ro.apical_min_resonance),registrations=registrations,apical_updates=stats["apical_replay_updates"]-before_updates,w_before=w_before,w_after=data_sha256(writer.ro.w_swr_dend_out),trace_before=trace_before,trace_after=tb.trace_digest(writer.ro))
                if candidate:rec.update(query_sha=candidate.query_sha,trace_payload=list(candidate.target))
                rec["source_eligible"]=eligible;native_callbacks.append(rec);emit(rec)
            return callback
        def snapshot(i):
            e=dict(stage="physiology",elapsed=i,tick=chem.tick,phase=chem.phase,process_s=chem.process_s,ado=chem.s.ado,ach=chem.s.ach,zone_ado=chem.zone_ado.detach().cpu().tolist(),zone_atp=chem.zone_atp.detach().cpu().tolist(),effective_load=list(chem.last_inputs.get("effective_load",[])),vlpo=chem.vlpo,orexin=chem.s.ox,tagged_replays=life.replay_events)
            phase_samples.append(e);emit(e)
        def serial(v):
            if isinstance(v,torch.Tensor):return tensor(v) if v.numel()<=4096 else dict(shape=list(v.shape),dtype=str(v.dtype),data_sha256=data_sha256(v))
            if isinstance(v,np.generic):return v.item()
            if isinstance(v,dict):return {str(k):serial(x)for k,x in v.items()}
            if isinstance(v,(list,tuple)):return [serial(x)for x in v]
            if isinstance(v,float)and not np.isfinite(v):return str(v)
            return v
        original_execute=bank._execute_prepared_swr
        def choose_window(prepared,cortical_write,learn,direction,language_replay_write,transition_policy,transition_report):
            populations,errs,epochs,interleaved,probs,k=prepared
            req(learn and chem.phase=="nrem"and 0<k<=len(bank.episodes),"actual naturally gated native replay window")
            bindings=[]
            for e in bank.episodes:
                p=e[5]if len(e)>5 else None;status,pin=validator.qualify(p)
                bindings.append(pin.source if status=="qualified_current_source"and pin is not None else None)
            windows=[_swr_window(i,k,len(bindings),direction,errs)[1]for i in range(len(bindings))]
            source_windows=[[bindings[j]for j in ix]for ix in windows]
            proposed=propose(probs.detach().double().numpy(),source_windows,sourceids,S,yy,D,R,selection_mode)
            use=torch.tensor(proposed["probabilities"],dtype=probs.dtype,device=probs.device)
            req(torch.all(use>0)and abs(float(use.sum())-1)<1e-6,"native seed support preserved")
            before_count=len(native_callbacks);rng_state=bank._rng.get_state().clone();before_rng=data_sha256(rng_state)
            actual=original_execute((populations,errs,epochs,interleaved,use,k),cortical_write,learn,direction,language_replay_write,transition_policy,transition_report)
            req(actual in windows,"actual native contiguous window, not fabricated callback list")
            emit(dict(stage="native_window_selection",tick=chem.tick,phase=chem.phase,mode=selection_mode,direction=direction,bindings=bindings,k=k,errs=tensor(errs),native=tensor(probs),used=tensor(use),windows=windows,proposal=proposed,selected=actual,rng_before=before_rng,rng_before_values=[tensor(rng_state[i:i+4096])for i in range(0,len(rng_state),4096)],rng_after=data_sha256(bank._rng.get_state()),callbacks=[r["source"]for r in native_callbacks[before_count:]],execution_permitted=False))
            return actual
        snapshot(0);prev=chem.phase;changes=[];natural_wake=None;wake_gate=None;actual_sleep_ticks=0;max_ado=float(chem.zone_ado.max());max_pressure=chem.process_s;physical=[]
        loads=np.zeros(core.moe_cortex.n_columns,dtype=np.float64);last_loads=np.zeros_like(loads);overlap=0;nrem=0;awake=0;rem=0
        # The instance factory is the actual composed owner's native callback seam.
        with orig.ar.hook(owner,"_swr_language_replay_writer",observing),orig.ar.hook(bank,"_execute_prepared_swr",choose_window):
            for i in range(1,budget+1):
                if i%64==0:limit()
                src,x=sources[((i-1)//5)%len(sources)]
                life.tick(core,x,hippocampal_learning_override=False)
                req(chem.tick==before+i,"one actual native physical tick")
                max_ado=max(max_ado,float(chem.zone_ado.max()));max_pressure=max(max_pressure,chem.process_s)
                ll=np.asarray(chem.last_inputs["effective_load"],dtype=np.float64);loads+=ll
                if i>budget-1024:last_loads+=ll
                nrem+=chem.phase=="nrem";awake+=chem.phase=="awake";rem+=chem.phase=="rem"
                mean_ado=float(chem.zone_ado.mean());mean_atp=float(chem.zone_atp.mean())
                if chem.phase=="nrem" and mean_ado>=.35 and chem.s.ach<=.4:overlap+=1
                physical.append((chem.tick,{"awake":0,"nrem":1,"rem":2}[chem.phase],chem.process_s,mean_ado,chem.s.ach,mean_atp,chem.vlpo,chem.s.ox,float(getattr(life._last_intero,"allostatic_drive",0.)),*ll.tolist()))
                if chem.phase=="awake" and prev!="awake":natural_wake=chem.tick
                observed_gate=None
                if natural_wake is not None and chem.is_awake:
                    observed_gate=float(life.modulator_bundle(core)["f_mod"])
                    emit(dict(stage="wake_gate_observation",tick=chem.tick,f_mod=observed_gate,natural_wake=natural_wake,process_s=chem.process_s,atp=mean_atp,phase=chem.phase,execution_permitted=False))
                ready=observed_gate is not None and observed_gate>0.

                if i%128==0 or i==budget or ready:
                    emit(dict(stage="physical_receipt",start=before+i-len(physical)+1,end=chem.tick,values=tensor(torch.tensor(physical,dtype=torch.float64))));physical.clear()
                if chem.phase!=prev:
                    rec=dict(stage="phase_transition",elapsed=i,tick=chem.tick,old=prev,new=chem.phase);changes.append(rec);emit(rec);emit(dict(stage="phase_report",tick=chem.tick,phase=chem.phase,sleep_report=serial(life.sleep_report)));prev=chem.phase
                if i%128==0 or i==budget or ready or (changes and changes[-1]["elapsed"]==i):snapshot(i)
                if ready:
                    actual_sleep_ticks=i;wake_gate=float(life.modulator_bundle(core)["f_mod"])
                    emit(dict(stage="wake_ready",tick=chem.tick,natural_wake=natural_wake,elapsed=i,f_mod=wake_gate,phase=chem.phase,process_s=chem.process_s,threshold=chem.cfg.sleep_threshold,atp=mean_atp,execution_permitted=False));break
        req(actual_sleep_ticks>0 and wake_gate is not None and wake_gate>0,"natural postwake plasticity opportunity")
        req(owner._swr_language_replay_writer==original_factory and "_swr_language_replay_writer"not in vars(owner),"instance callback restored")
        req(bank._execute_prepared_swr==original_execute and "_execute_prepared_swr"not in vars(bank),"instance selection hook restored")
        req(chem.is_awake and int(writer.ro.w_ca3_attractors.shape[0])==len(writer.rows),"actual naturally awake contextual owner")
        post=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"post","fact",ctrl,emit,limit,max_tokens=2)
        compare(core,writer,ctrl,nr,chem,held,ids,Flat,observe,GenerationCase,score_raw,emit,limit,post,sparse,native_callbacks)
        debt=[r["source"]for r in native_callbacks if r["source_eligible"]]
        req(len(debt)==len(set(debt))==4,"equal actual source-backed native callback dose")
        # Evaluation may replace episode identity. Re-pin in the trusted
        # exact restored native state and validate actual source/fact again.
        life=core.life;bank=life.hippo.episodic;renewed=Provenance(writer,bank,training)
        def repin():
            bank=core.life.hippo.episodic;v=Provenance(writer,bank,training);current={}
            for ep in bank.episodes:
                status,p=v.pin(ep);req(p is not None and v.qualify(p.payload)[0]=="qualified_current_source"and v.geometry(p.payload,p)==prior_payloads[p.source],"exact postwake actual payload repin");current[p.source]=p
            v.seal();req(len(current)==18 and set(debt)<=set(current)and all(writer.leaf_current(sid)for sid in current),"live qualified source and replay debt");return current
        pins=repin();renewed_sources=set(pins)
        w0=nr.data_sha256(core.spiking_language_loop.w_projector);tick0=chem.tick;current={};targets={};unavailable=[]
        for sid,pin in sorted(pins.items()):
            # Source target derives only from actual original acquisition and
            # current pinned native payload; never pass it to the free read.
            acq=SimpleNamespace(source=sid,target=pin.target,pair_id=pin.payload["learning_receipt"]["pair_id"])
            v=recover_actual_probe(core,Flat,mapping[sid],1,acq,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
            if v is None:unavailable.append(sid)
            else:current[sid]=v[0];targets[sid]=pin.target[0]
        req(set(repin())==renewed_sources and nr.data_sha256(core.spiking_language_loop.w_projector)==w0 and chem.tick==tick0,"exact current awake owner after source-only read")
        W=core.spiking_language_loop.w_projector
        for lo in range(0,50257,4096):emit(dict(stage="wake_projector_chunk",left=lo,right=min(lo+4096,50257),weight=pack_chunk(W[:,lo:lo+4096],lo,min(lo+4096,50257)),execution_permitted=False))
        fmod=float(life.modulator_bundle(core)["f_mod"])
        rate=float(core.spiking_language_loop.learning_rate);modulation=float(core._language_learning_gain());gain=rate*min(2.5,max(0.,modulation))
        req(np.isfinite(rate)and rate>0 and np.isfinite(gain)and gain>0 and abs(modulation-min(2.2,2.2*fmod))<1e-12,"actual wake local gain contract")
        incomplete=[r for r in history_missing if r["source"]in debt]
        if unavailable:
            historical=dict(status="ABSTAIN_CURRENT_PROBE_UNAVAILABLE",unavailable=unavailable,execution_permitted=False);current_gain=historical.copy()
        elif incomplete:
            historical=dict(status="ABSTAIN_HISTORY_POSITION_UNAVAILABLE",missing=incomplete,execution_permitted=False);current_gain=historical.copy()
        else:
            local={k:[(history[k][pos][1],history[k][pos][2],history[k][pos][3])for pos in (0,1)]for k in debt}
            historical=evaluate(W.detach().numpy(),current,targets,local,debt)
            local_current={k:[(z,e,gain)for z,e,g in v]for k,v in local.items()}
            current_gain=evaluate(W.detach().numpy(),current,targets,local_current,debt)
        decision=current_gain if a.arm=="current_guard" else historical
        emit(dict(stage="wake_debt_forecast",clock=chem.tick,projector_sha=w0,decision=historical,arm=a.arm,debt=debt,execution_permitted=False))
        emit(dict(stage="current_wake_gain_forecast",clock=chem.tick,projector_sha=w0,decision=current_gain,selected_decision=decision,arm=a.arm,debt=debt,f_mod=fmod,learning_rate=rate,task_modulation=modulation,effective_gain=gain,execution_permitted=False))
        emit(dict(stage="postwake_debt",sources=debt,actual_callback_count=len(native_callbacks),clock=chem.tick,owner=nr.digest(core),qualified_sources=len(renewed_sources),execution_permitted=False))
        # One real original native learning lesson per selected qualified source.
        # No apical path steering; ordinary local rank-one training and source writer.
        # Awakening is necessary but not sufficient for native plasticity.
        # Observe the exact ordinary trainer's gate; never override it or
        # count a rejected training attempt as a successful lesson.
        gate=float(life.modulator_bundle(core)["f_mod"])
        emit(dict(stage="postwake_gate",clock=chem.tick,phase=chem.phase,awake=bool(chem.is_awake),f_mod=gate,process_s=float(chem.process_s),sleep_threshold=float(chem.cfg.sleep_threshold),atp=chem._validated_fraction_pool("zone_atp").tolist(),owner=nr.digest(core),execution_permitted=False))
        final=None;debt_ticks=0;debt_status="SENSORY_CONTROL";req(gate>0. and chem.tick==before+actual_sleep_ticks,"same real gate after evaluation restore")
        if a.arm=="debt" or a.arm in ("historical_guard","current_guard") and decision["status"]=="PROPOSE_CURRENT_VALIDATION":
            replay_ctrl=ol.OctQuery(core,writer,"context",emit);guard=mg.Guard("protect",emit)
            def replay_factory(loop,mode,cap=None,eos=50256):
                scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
            awake_before=chem.tick
            try:
                with orig.ar.hook(orig.ar,"PositionScope",replay_factory),orig.ar.hook(sl,"_update_projector",guard):
                    orig.train_wave(core,Flat,[mapping[sid]for sid in debt],Pair,2,"context",writer,replay_ctrl,emit,nr,limit)
            finally:guard.detach()
            req(chem.tick==awake_before+40 and len(writer.rows)==18 and writer.fact_bank.counts()["events"]==22,"actual matched postwake awake rehearsal")
            final=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"debt","fact",ctrl,emit,limit,max_tokens=2)
            debt_ticks=40;debt_status="APPLIED"
        else:
            c0=chem.tick;receipts=[]
            for j in range(1,41):
                src,x=sources[((actual_sleep_ticks+j-1)//5)%len(sources)]
                life.tick(core,x,hippocampal_learning_override=False);req(chem.is_awake and chem.tick==c0+j,"matched actual awake sensory tick")
                receipts.append([int(chem.tick),float(life.modulator_bundle(core)["f_mod"]),float(chem.process_s)])
            req(len(writer.rows)==18 and writer.fact_bank.counts()["events"]==18,"no teacher mutation in sensory control")
            emit(dict(stage="sensory_control",start=c0+1,end=chem.tick,values=receipts,execution_permitted=False))
            final=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"debt","fact",ctrl,emit,limit,max_tokens=2)
            if a.arm in ("historical_guard","current_guard"):debt_status="FORECAST_DEFERRED_SENSORY"
        req(chem.tick==before+actual_sleep_ticks+40,"exact matched postwake physical dose")
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,pre_exact=sum(bool(r["exact"])for r in pre.values()),post_exact=sum(bool(r["exact"])for r in post.values()),debt_exact=sum(bool(r["exact"])for r in final.values())if final is not None else None,retained=sum(bool(pre[k]["exact"]and final[k]["exact"])for k in pre)if final is not None else None,debt_status=debt_status,postwake_train_ticks=debt_ticks,postwake_physical_ticks=40,natural_wake=natural_wake,wake_ready_tick=before+actual_sleep_ticks,debt=debt,apical_updates=sum(r["apical_updates"]for r in native_callbacks),train_ticks=180,physical_ticks=actual_sleep_ticks,clock=chem.tick,phase=chem.phase,max_zone_ado=max_ado,max_process_s=max_pressure,phase_transitions=changes,actual_swr_callbacks=len(native_callbacks),callback_counts=counts,mean_effective_load=(loads/actual_sleep_ticks).tolist(),phase_ticks=dict(awake=awake,nrem=nrem,rem=rem),actual_nrem_mean_zone_overlap=overlap,sleep_report=serial(life.sleep_report),tagged_replays=life.replay_events,rows_before=18,rows_after=int(writer.ro.w_ca3_attractors.shape[0]),trace_digest_after=tb.trace_digest(writer.ro),row_digest_after=capture_bank(writer.ro).digest(),owner_after=nr.digest(core),natural_sleep_requested=False,apical_write_permitted=True,wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--calibration",type=Path,required=True);p.add_argument("--arm",choices=ARMS,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=500*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
