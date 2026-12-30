"""Actual native soma comparator observer, three fixed A144 arms."""
import argparse,contextlib,importlib.util,inspect,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
for v in (19,27):sys.path.insert(0,str(ROOT/f"purple_context_v{v}"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
p19=p27.p19
def snapshot(core):
    out=dict(cells=0,down=0,refractory=0,atp_eligible=0,atp_sum=0.,metabolic_gate_cells=0)
    for c in core.moe_cortex.columns:
        p=c.pyr;e=p.energy.detach();d=p.down_phase_mask;r=p.refr
        p19.req(e.shape==d.shape and e.shape==r.shape and bool(torch.isfinite(e).all()),"real finite matched somatic state")
        out["cells"]+=e.numel();out["down"]+=int(d.sum());out["refractory"]+=int((r>0).sum());out["atp_eligible"]+=int((e>=p.theta_up_atp).sum());out["atp_sum"]+=float(e.sum(dtype=torch.float64));out["metabolic_gate_cells"]+=e.numel()*int(bool(p.enable_elif_metabolic_gate))
    return out
def window_summary(core,result):
    frames=tuple(getattr(result,"zone_event_frames",()))
    observed=0;proposal=0;winner=0;active=0;frame_event=0
    zone_cells=zone_pos=zone_gated_pos=zone_frames_with_spikes=zone_frames_with_weighted_spikes=0
    gate_zones=positive_gates=active_zone_count=0;gate_sum=0.0
    for f in frames:
        a=getattr(f,"mesh_activity",None);w=getattr(f,"mesh_winner_zones",None);z=getattr(f,"mesh_final_source",None)
        if not isinstance(a,torch.Tensor):continue
        p19.req(isinstance(w,torch.Tensor)and isinstance(z,torch.Tensor)and a.shape==w.shape==z.shape,"actual final Mesh source arrays")
        observed+=a.numel();proposal+=int((w>=0).sum());winner+=int((z>=0).sum());active+=int((a>0).sum());frame_event+=int(bool((z>=0).any()))
        spikes=f.spikes_by_zone;weights=f.zone_weights
        p19.req(spikes.ndim==3 and weights.ndim==1 and spikes.shape[0]==weights.numel() and bool(torch.isfinite(spikes).all()) and bool(torch.isfinite(weights).all()) and bool((weights>=0).all()),"actual pre-Mesh zone input domains")
        pos=spikes>0;gated=pos & (weights.view(-1,1,1)>0)
        zone_cells+=spikes.numel();zone_pos+=int(pos.sum());zone_gated_pos+=int(gated.sum())
        zone_frames_with_spikes+=int(bool(pos.any()));zone_frames_with_weighted_spikes+=int(bool(gated.any()))
        gate_zones+=weights.numel();positive_gates+=int((weights>0).sum());active_zone_count+=len(f.active_zone_ids);gate_sum+=float(weights.sum(dtype=torch.float64))
    x=result.combined_spikes;p19.req(isinstance(x,torch.Tensor)and bool(torch.isfinite(x).all()),"actual cortical combined activity")
    return dict(frames=len(frames),observed_mesh_cells=observed,zonal_proposals=proposal,final_zonal=winner,mesh_active=active,zonal_event_frames=frame_event,positive_cortical_summary_cells=int((x>0).sum()),cortical_summary_cells=x.numel(),zone_spike_cells=zone_cells,zone_positive_spikes=zone_pos,zone_weighted_positive_spikes=zone_gated_pos,zone_frames_with_spikes=zone_frames_with_spikes,zone_frames_with_weighted_spikes=zone_frames_with_weighted_spikes,gate_zones=gate_zones,positive_gates=positive_gates,active_zone_count=active_zone_count,gate_sum=gate_sum)
def scalars(x):
    y=x.detach()
    p19.req(y.numel()>0 and bool(torch.isfinite(y).all()),"finite native tensor observation")
    return dict(n=y.numel(),sum=float(y.sum(dtype=torch.float64)),lo=float(y.min()),hi=float(y.max()))
def pool_observer(pool,cid,clock,records):
    from ziwago.core.neuron import USNeuronPool
    original=pool.step;fn=inspect.unwrap(USNeuronPool.step);code=fn.__code__
    p19.req(isinstance(pool,USNeuronPool),"actual native pyramidal pool")
    lines,start=inspect.getsourcelines(fn)
    compare=[start+i for i,t in enumerate(lines)if t.strip()=="s = (self.v_s > theta_eff).float() * (self.refr <= 0).float()"]
    emit=[start+i for i,t in enumerate(lines)if t.strip()=="self.refr = (self.refr - 1.0).clamp(min=0.0) + s * c.refractory"]
    p19.req(len(compare)==len(emit)==1,"one exact native decision and emitted comparator location")
    def wrapped(*args,**kwargs):
        p19.req(sys.gettrace() is None,"isolated native comparator observer")
        row={}
        def trace(frame,event,arg):
            if event!="line":return trace
            l=frame.f_locals
            if frame.f_lineno==compare[0]:
                p19.req(not row and l["self"]is pool,"one actual soma comparator on bound pool")
                v=pool.v_s;theta=l["theta_eff"];B=l["B"];inf=l["v_inf"];qs=l["qs"]
                margin=v-theta;raw=v>theta;blocked=raw&(pool.refr>0)
                tensors=dict(v_s=v,theta_eff=theta,theta_base=pool.theta_base,theta_native=pool.theta,margin=margin,entry_margin=B-theta,voltage_delta=v-B,equilibrium_margin=inf-theta,basal_v=pool.v_d,apical_v=pool.v_a,basal_g=l["g_ff_eff"],apical_g=l["g_fb_eff"],soma_inh_g=l["g_inh"],metabolic_g=l["g_met"],gpcr_g=l["g_gpcr"],g_total=l["g_tot"],soma_keep=qs,plateau=l["apical_plateau"],noise=pool.noise)
                p19.req(all(x.shape==v.shape for x in tensors.values()),"actual shape matched somatic channels")
                row.update(cid=cid,tick=int(clock()),cells=v.numel(),raw_supra=int(raw.sum()),refractory_blocked=int(blocked.sum()),equilibrium_supra=int((inf>theta).sum()),entry_supra=int((B>theta).sum()),native_exact_step_maxerr=float((v-(inf+(B-inf)*qs)).abs().max()),channels={k:scalars(x)for k,x in tensors.items()})
            if frame.f_lineno==emit[0]:
                p19.req(row and "emitted"not in row,"exact emitted comparison")
                ss=l["s"];row["emitted"]=int((ss>0).sum());row["down_after"]=int(pool.down_phase_mask.sum());row["metabolic_blocked"]=row["raw_supra"]-row["refractory_blocked"]-row["emitted"]
                p19.req(0<=row["metabolic_blocked"]<=row["down_after"] and row["native_exact_step_maxerr"]==0.,"native comparator and exact step")
            return trace
        def dispatch(frame,event,arg):
            if event=="call" and frame.f_code is code and frame.f_locals.get("self")is pool:return trace
            return None
        sys.settrace(dispatch)
        try:result=original(*args,**kwargs)
        finally:sys.settrace(None)
        p19.req(row and "emitted"in row and row["emitted"]==int((result.s>0).sum()),"actual returned somatic event receipt")
        records.append(row);return result
    return wrapped
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--seed",type=int,choices=(2963,2971),required=True);p.add_argument("--credit",choices=("stock","dose"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route="context";a.waves=0 if a.smoke else 6;a.eval_each=False;a.recovery=not a.smoke;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;telemetry={}
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        if tag not in (("initial",) if a.smoke else ("A6","cap1")):return old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        calls=[];original_generation=core.pure_neural_generate_response;original_window=core._present_language_window
        def generate(*args,**kwargs):
            calls.append([]);return original_generation(*args,**kwargs)
        def language_window(*args,**kwargs):
            p19.req(calls,"scoped native generation")
            life=core.life;original_present=life.present;group=[];calls[-1].append(group)
            def present(*pa,**pk):
                before=snapshot(core);start=int(core.chemistry.tick)
                ticks=[]
                with contextlib.ExitStack()as hooks:
                    for cid,col in enumerate(core.moe_cortex.columns):
                        hooks.enter_context(p19.ar.hook(col.pyr,"step",pool_observer(col.pyr,cid,lambda:core.moe_cortex.global_clock_tick,ticks)))
                    result=original_present(*pa,**pk)
                after=snapshot(core);end=int(core.chemistry.tick);s=window_summary(core,result)
                frames=tuple(result.zone_event_frames)
                expected={(int(f.tick_id),int(cid)):int((f.spikes_by_zone[cid]>0).sum())for f in frames for cid in f.active_zone_ids}
                actual={(t["tick"],t["cid"]):t["emitted"]for t in ticks}
                p19.req(len(actual)==len(ticks) and actual==expected,"exact native active zone/tick/spike match")
                p19.req(s["frames"]==end-start and s["frames"]>0,"actual native window frame clock")
                group.append(dict(before=before,after=after,clock=end-start,onset=bool(pk.get("token_event_at_start",True)),summary=s,comparator=ticks))
                return result
            with p19.ar.hook(life,"present",present):return original_window(*args,**kwargs)
        with contextlib.ExitStack()as stack:
            stack.enter_context(p19.ar.hook(core,"pure_neural_generate_response",generate));stack.enter_context(p19.ar.hook(core,"_present_language_window",language_window))
            result=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        p19.req(len(calls)==len(result) and all(calls),"actual native per-query telemetry")
        telemetry[tag]=[dict(key=z["key"],windows=w)for z,w in zip(result,calls)]
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay
    r["variant"]="observer_smoke" if a.smoke else "observed_A144_soma_comparator";r["physiology"]=telemetry
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,flush=True)
if __name__=="__main__":main()
