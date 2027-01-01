"""Native postwake source-attributed learned-apical read localization.

A fixed source-only sensory stream advances native ticks; no requested sleep,
direct chemistry edits, synthetic callbacks or language apical writes.
Other native physiological/replay operations are not disabled.
"""
import argparse,hashlib,json,random,resource,time,inspect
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
import importlib.util,sys
_cp=Path(__file__).resolve().parents[2]/"confidence_preserving_apical"/"transport.py"
if hashlib.sha256(_cp.read_bytes()).hexdigest()!="403df7c62b6e23780226f81fd88b3935051bba69d058e28ce4f1e0bf8997611c":raise RuntimeError("exact qualified Wave8 confidence transport")
_cs=importlib.util.spec_from_file_location("yellow_y62_confidence_transport",_cp)
_cm=importlib.util.module_from_spec(_cs);sys.modules[_cs.name]=_cm;_cs.loader.exec_module(_cm)
confidence_transport=_cm.transport
SEEDS=(3461,)
ARMS=("recovery_guarded",)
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
    start=time.monotonic();budget=18432;cal=json.load(a.calibration.open())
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
        if a.arm=="recovery_revoked":
            req(a.seed==3461,"prospective known actual selected source only")
            sid="train-0-7-giver-1";r=writer.leaves[sid][1];writer.leaf_registry.revoke(r.occurrence_id)
            emit(dict(stage="revocation",kind="stored_context",source=sid,receipt=r.occurrence_id))
        # Only actual source input BPE, not content labels or generated answers.
        sources=[(r["key"],core.compute_stimulus_vec64(list(r["prompt_ids"])).detach().clone())for r in scheduled]
        emit(dict(stage="sensory_stream",sources=[dict(source=s,vector=tensor(v))for s,v in sources],cadence=5,owner=nr.digest(core),trace_digest=tb.trace_digest(writer.ro),row_digest=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows()))
        chem=core.chemistry;before=chem.tick;original_factory=owner._swr_language_replay_writer
        previous=asdict(chem.physiology_cfg);req(previous["sleep_recovery_multiplier"]==cal["default_recovery"],"exact default acquisition physiology")
        def chemistry_state():return data_sha256(dict(tick=chem.tick,phase=chem.phase,pressure=chem.process_s,zone_ado=chem.zone_ado,zone_atp=chem.zone_atp,transmitters=dict(vars(chem.s)),vlpo=chem.vlpo))
        state_before=chemistry_state()
        if a.arm!="default_observe":chem.physiology_cfg.sleep_recovery_multiplier=float(cal["calibrated_recovery"])
        current=asdict(chem.physiology_cfg);req([k for k in previous if previous[k]!=current[k]]==([]if a.arm=="default_observe"else["sleep_recovery_multiplier"]),"one explicit model parameter changed")
        state_after=chemistry_state();req(state_before==state_after,"no direct chemistry-state change")
        emit(dict(stage="calibration_applied",tick=before,previous=previous,current=current,chemistry_state_unchanged=True,chemistry_before=state_before,chemistry_after=state_after,physiology_version="sleep-recovery-calibration-v1"))
        native_callbacks=[];phase_samples=[];counts={};delta_by_row={}
        def chunks(matrix):
            n=max(1,4096//matrix.shape[1])
            return [tensor(matrix[j:j+n])for j in range(0,matrix.shape[0],n)]
        Wbase=writer.ro.w_swr_dend_out.detach().clone()
        base_rows=torch.nonzero((Wbase!=0).any(dim=1),as_tuple=False).flatten()
        emit(dict(stage="apical_delta_base",shape=list(Wbase.shape),vocab=list(writer.ro.col_to_tok),rows=base_rows.tolist(),values=chunks(Wbase.index_select(0,base_rows)),weight_sha=data_sha256(Wbase),execution_permitted=False))
        def observing(stats):
            native_writer=original_factory(stats)
            def callback(payload,error):
                status,p=validator.qualify(payload);candidate=validator.pins.get(id(payload))
                resolved=writer.ro.resolve_episode_pole(payload["query"])[0] if p else None
                allowed=a.arm in ("recovery_guarded","recovery_revoked")and p is not None and resolved==p.row
                counts[status]=counts.get(status,0)+1
                trace_before=tb.trace_digest(writer.ro);w_before=data_sha256(writer.ro.w_swr_dend_out);before_updates=stats["apical_replay_updates"]
                registrations=[]
                if allowed:
                    local_before=writer.ro.w_swr_dend_out.detach().clone()
                    old_register=writer.ro.register_episode_trace
                    def register(row,ids):
                        req(row==p.row and tuple(ids)==p.target,"native replay registration scope")
                        registrations.append(row);return old_register(row,ids)
                    with orig.ar.hook(writer.ro,"register_episode_trace",register):native_writer(payload,error)
                    req(validator.qualify(payload)[0]=="qualified_current_source"and tb.trace_digest(writer.ro)==trace_before,"current native source and exact trace after replay")
                    actual_after=writer.ro.w_swr_dend_out.detach()
                    req(actual_after.shape==local_before.shape==Wbase.shape,"unchanged native apical matrix shape")
                    ix=torch.nonzero((actual_after!=local_before).any(dim=1),as_tuple=False).flatten()
                    before_vals=local_before.index_select(0,ix);after_vals=actual_after.index_select(0,ix)
                    if len(ix):
                        ds=delta_by_row.setdefault(p.row,torch.zeros_like(Wbase,dtype=torch.float64))
                        ds[ix]+=after_vals.double()-before_vals.double()
                    emit(dict(stage="apical_delta_capture",tick=chem.tick,source=p.source,row=p.row,rows=ix.tolist(),before=chunks(before_vals),after=chunks(after_vals),w_before=w_before,w_after=data_sha256(actual_after),execution_permitted=False))

                else:stats["episodes_seen"]+=1;stats["apical_replay_skipped"]+=1
                rec=dict(stage="actual_swr_callback",tick=chem.tick,phase=chem.phase,status=status,source=candidate.source if candidate else None,row=candidate.row if candidate else None,actual_error=float(error),apical_write_permitted=allowed,native_resolved=resolved,registrations=registrations,apical_updates=stats["apical_replay_updates"]-before_updates,w_before=w_before,w_after=data_sha256(writer.ro.w_swr_dend_out),trace_before=trace_before,trace_after=tb.trace_digest(writer.ro))
                if candidate:rec.update(query_sha=candidate.query_sha,trace_payload=list(candidate.target))
                native_callbacks.append(rec);emit(rec)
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
        snapshot(0);prev=chem.phase;changes=[];max_ado=float(chem.zone_ado.max());max_pressure=chem.process_s;physical=[]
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
                mean_ado=float(chem.zone_ado.mean());mean_atp=float(chem.zone_atp.mean())
                if chem.phase=="nrem" and mean_ado>=.35 and chem.s.ach<=.4:overlap+=1
                physical.append((chem.tick,{"awake":0,"nrem":1,"rem":2}[chem.phase],chem.process_s,mean_ado,chem.s.ach,mean_atp,chem.vlpo,chem.s.ox,float(getattr(life._last_intero,"allostatic_drive",0.)),*ll.tolist()))
                if i%128==0 or i==budget:
                    emit(dict(stage="physical_receipt",start=before+i-len(physical)+1,end=chem.tick,values=tensor(torch.tensor(physical,dtype=torch.float64))));physical.clear()
                if chem.phase!=prev:
                    rec=dict(stage="phase_transition",elapsed=i,tick=chem.tick,old=prev,new=chem.phase);changes.append(rec);emit(rec);emit(dict(stage="phase_report",tick=chem.tick,phase=chem.phase,sleep_report=serial(life.sleep_report)));prev=chem.phase
                if i%128==0 or i==budget or (changes and changes[-1]["elapsed"]==i):snapshot(i)
        req(owner._swr_language_replay_writer==original_factory and "_swr_language_replay_writer"not in vars(owner),"instance callback restored")
        post=None;read_modes={}
        if chem.is_awake and int(writer.ro.w_ca3_attractors.shape[0])==len(writer.rows):
            post=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,"post","fact",ctrl,emit,limit,max_tokens=2)
            read_modes["stock"]=post
            # Actual current source row with at least one real SWR write.
            replayed={r["row"]:r["source"]for r in native_callbacks if r["apical_updates"]>0}
            req(len(replayed)==4,"actual known four replay-written rows")
            emit(dict(stage="read_isolation_anchor",replayed=replayed,swr_poles=int(writer.ro.w_swr_poles.shape[0]),owner=nr.digest(core),clock=chem.tick,weight_sha=data_sha256(writer.ro.w_swr_dend_out),trace_digest=tb.trace_digest(writer.ro)))
            ro=writer.ro;old_apical=ro.apical_logits;old_components=core._language_token_components
            old_code=ro.apical_episode_code;old_score=core._language_score_context
            bounded_modes=("bounded_source","bounded_sham","bounded_opposite");stamp=[None];pending=[None]
            req(set(delta_by_row)==set(replayed),"exact actual written row delta inventory")
            all_reconstructed=(Wbase.double()+sum(delta_by_row.values())).to(Wbase)
            req(torch.equal(all_reconstructed,ro.w_swr_dend_out),"actual exact FP32 apical telescoping reconstruction")
            order=sorted(replayed);sham={r:order[(i+1)%len(order)]for i,r in enumerate(order)}
            norms={r:float(d.norm())for r,d in delta_by_row.items()};req(all(v>0 for v in norms.values()),"actual nonzero source deltas")
            emit(dict(stage="apical_delta_final",global_sha=data_sha256(all_reconstructed),row_norms=norms,sham=sham,execution_permitted=False))
            def gate(mode):
                def gated(*args,**kw):
                    selected=ctrl.selected;row=selected.receipt.row if selected is not None and selected.authority else None
                    sid=ctrl.event.source_id if ctrl.event else None
                    permit=ctrl.fact_permit
                    eligible=False
                    if row is not None and row in replayed and sid is not None and permit is not None:
                        train_sid=replayed[row]
                        eligible=writer.row_current(row)and writer.leaf_current(train_sid)and writer.leaf_current(sid)and writer.leaves[train_sid][0].key==writer.leaves[sid][0].key and writer.current_fact(sid,permit)
                    allowed=mode in ("scoped_apical","source_only","source_sham",*bounded_modes)and eligible
                    donor=None;scale=None;score_receipt=None;code_receipt=None;matrix_sha=None;gain=None
                    if allowed and mode in ("source_only","source_sham",*bounded_modes):
                        donor=sham[row]if mode=="source_sham"else row;scale=norms[row]/norms[donor]if mode=="source_sham"else 1.
                        bound=inspect.signature(old_apical).bind_partial(*args,**kw);bound.apply_defaults()
                        code=bound.arguments["d_apical"];gain=float(bound.arguments["gate"]);cols=bound.arguments.get("candidate_cols")
                        req(code is not None and cols is None and gain>0,"actual complete apical score context")
                        Wderived=(Wbase.double()+scale*delta_by_row[donor]).to(Wbase)
                        result=gain*ro._sparse_logits(code,Wderived,len(ro.col_to_tok))
                        score_receipt=tensor(result);code_receipt=chunks(code.reshape(-1,1));matrix_sha=data_sha256(Wderived)
                        if mode in bounded_modes:
                            req(stamp[0] is not None and pending[0] is None and stamp[0]["source"]==sid and stamp[0]["code_sha"]==data_sha256(code),"actual one-shot matching apical cue and learned code")
                            pending[0]=(mode,sid,row,stamp[0]["cue"],result.detach().clone())

                    else:result=old_apical(*args,**kw)if allowed else None
                    stamp[0]=None
                    emit(dict(stage="read_isolation_gate",mode=mode,source=sid,row=row,eligible=eligible,learned_context_allowed=allowed,actual_result_nonempty=result is not None,target_input=False,tick=chem.tick,donor=donor,scale=scale,code=code_receipt,score=score_receipt,matrix_sha=matrix_sha,gain=gain))

                    return result
                return gated
            def observed_code(cue,*args,**kw):
                req(pending[0]is None,"unconsumed bounded replay score")
                actual=old_code(cue,*args,**kw);sid=ctrl.event.source_id if ctrl.event else None
                stamp[0]=dict(source=sid,cue=cue.detach().clone(),code_sha=data_sha256(actual))
                return actual
            def observed_score(token_ids,scores,like,*args,**kw):
                v=old_score(token_ids,scores,like,*args,**kw)
                if pending[0]is None:return v
                mode,sid,row,cue,expected=pending[0];pending[0]=None
                req(ctrl.event is not None and ctrl.event.source_id==sid and ctrl.selected is not None and ctrl.selected.receipt.row==row and torch.is_tensor(scores)and data_sha256(scores)==data_sha256(expected)and list(token_ids)==list(ro.col_to_tok),"exact current replay-only score consumption")
                unit=torch.nn.functional.normalize(cue.detach().to(v),p=2,dim=0)
                if float(v.norm())==0.:
                    out=v;status="native_flat_fallback";conf=angle=nominal=0.
                else:
                    t=confidence_transport(unit.cpu().numpy(),v.detach().cpu().numpy(),expected.cpu().numpy(),mode={"bounded_source":"source_residual","bounded_sham":"sham","bounded_opposite":"opposite"}[mode])
                    out=torch.from_numpy(t.vector.copy()).to(v);status=t.status;conf=t.confidence;angle=t.actual_angle;nominal=t.nominal_angle
                emit(dict(stage="bounded_apical_transport",mode=mode,source=sid,row=row,clock=int(chem.tick),source_cue=tensor(cue),unit_cue=tensor(unit),native_replay_context=tensor(v),actual_score=tensor(expected),actual_output=tensor(out),confidence=conf,nominal_angle=nominal,actual_angle=angle,status=status,target_input=False,execution_permitted=False))
                return out
            for mode in ("fallback_all","scoped_apical","source_only","source_sham",*bounded_modes,"full_swr_ablation","stock_repeat"):
                if mode in ("fallback_all","scoped_apical","source_only","source_sham"):
                    with orig.ar.hook(ro,"apical_logits",gate(mode)):
                        read_modes[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
                elif mode in bounded_modes:
                    import contextlib
                    with contextlib.ExitStack()as stack:
                        stack.enter_context(orig.ar.hook(ro,"apical_logits",gate(mode)))
                        stack.enter_context(orig.ar.hook(ro,"apical_episode_code",observed_code))
                        stack.enter_context(orig.ar.hook(core,"_language_score_context",observed_score))
                        read_modes[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
                    req(pending[0]is None,"all actual bounded score contexts consumed exactly once")
                elif mode=="full_swr_ablation":
                    def ablated(*args,**kw):
                        bound=inspect.signature(old_components).bind_partial(*args,**kw);d=dict(bound.arguments.get("ablation")or {});d["readout_swr"]=True;bound.arguments["ablation"]=d
                        return old_components(*bound.args,**bound.kwargs)
                    with orig.ar.hook(core,"_language_token_components",ablated):
                        read_modes[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
                else:read_modes[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
            fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
            req(all(all(post[k][f]==read_modes["stock_repeat"][k][f]for f in fields)for k in post),"exact repeated stock native read")
            summary={}
            for mode,v in read_modes.items():
                summary[mode]=dict(exact=sum(bool(r["exact"])for r in v.values()),replayed_exact=sum(bool(r["exact"])for k,r in v.items()if any(e["stage"]=="relation_selected"and e["authority"]and e["row"]in replayed for e in r["scoped"])),eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in v.values()))
            emit(dict(stage="read_isolation_result",modes=summary,stock_repeat_exact=True,owner=nr.digest(core),clock=chem.tick))
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,pre_exact=sum(bool(r["exact"])for r in pre.values()),post_exact=None if post is None else sum(bool(r["exact"])for r in post.values()),retained=None if post is None else sum(bool(pre[k]["exact"]and post[k]["exact"])for k in pre),apical_updates=sum(r["apical_updates"]for r in native_callbacks),train_ticks=180,physical_ticks=budget,clock=chem.tick,phase=chem.phase,max_zone_ado=max_ado,max_process_s=max_pressure,phase_transitions=changes,actual_swr_callbacks=len(native_callbacks),callback_counts=counts,mean_effective_load=(loads/budget).tolist(),last1024_effective_load=(last_loads/1024).tolist(),phase_ticks=dict(awake=awake,nrem=nrem,rem=rem),actual_nrem_mean_zone_overlap=overlap,sleep_report=serial(life.sleep_report),tagged_replays=life.replay_events,rows_before=18,rows_after=int(writer.ro.w_ca3_attractors.shape[0]),trace_digest_after=tb.trace_digest(writer.ro),row_digest_after=capture_bank(writer.ro).digest(),owner_after=nr.digest(core),natural_sleep_requested=False,apical_write_permitted=a.arm in ("recovery_guarded","recovery_revoked"),wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--calibration",type=Path,required=True);p.add_argument("--arm",choices=ARMS,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=450*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
