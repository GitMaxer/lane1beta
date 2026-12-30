"""Exact P39 replay with actual pre-Mesh zone event/gate inventories."""
import argparse,contextlib,importlib.util,json,sys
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
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route="context";a.seed=2963;a.credit="dose";a.waves=6;a.eval_each=False;a.recovery=True;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;telemetry={}
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        if tag not in ("A6","cap1"):return old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        calls=[];original_generation=core.pure_neural_generate_response;original_window=core._present_language_window
        def generate(*args,**kwargs):
            calls.append([]);return original_generation(*args,**kwargs)
        def language_window(*args,**kwargs):
            p19.req(calls,"scoped native generation")
            life=core.life;original_present=life.present;group=[];calls[-1].append(group)
            def present(*pa,**pk):
                before=snapshot(core);start=int(core.chemistry.tick)
                result=original_present(*pa,**pk)
                after=snapshot(core);end=int(core.chemistry.tick);s=window_summary(core,result)
                p19.req(s["frames"]==end-start and s["frames"]>0,"actual native window frame clock")
                group.append(dict(before=before,after=after,clock=end-start,onset=bool(pk.get("token_event_at_start",True)),summary=s))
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
    r["variant"]="observed_A144_premesh";r["physiology"]=telemetry
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,flush=True)
if __name__=="__main__":main()
