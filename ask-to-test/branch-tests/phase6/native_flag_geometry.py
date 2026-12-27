"""PR19 flag ablation, fresh native Flat, real GPT-2 BPE/VSA, no checkpoint or training.
Run from an exact pinned source checkout with its imports on PYTHONPATH.
Example: python native_geometry_probe.py --assets /tmp/assets --zones 16 --width 1024 --device cpu
Synthetic original prompts; 4 physical ticks/window, native automatic routing.
This measures hardware/runtime and event support, NOT language accuracy or G3.
"""
import argparse, hashlib, json, os, random, statistics, time
from pathlib import Path
import numpy as np
import psutil
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--zones',type=int,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,default=71);p.add_argument('--repeats',type=int,default=2);p.add_argument('--windows',type=int,default=8);p.add_argument('--arm',choices=['main_stock','candidate_stock','dense','sparse','sparse_telemetry','pv01','pv05','pv15','pv3'],required=True);p.add_argument('--profile',action='store_true');a=p.parse_args()
proc=psutil.Process(); torch.set_num_threads(2); random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
if a.device=='cuda':
    assert torch.cuda.is_available();torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def sync():
    if a.device=='cuda':torch.cuda.synchronize()
def rss():return proc.memory_info().rss/2**20
def emit(x):print(json.dumps(x,ensure_ascii=False),flush=True)
assets=a.assets/'data'/'gpt2'
file_sha={n:hashlib.sha256((assets/n).read_bytes()).hexdigest() for n in ('vocab.json','merges.txt')}
emit({'stage':'start','arm':a.arm,'zones':a.zones,'width':a.width,'device':a.device,'seed':a.seed,'torch':torch.__version__,'threads':torch.get_num_threads(),'asset_sha256':file_sha,'rss_mib':rss(),'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None})
t=time.perf_counter();c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation="coincidence",collect_telemetry=(a.arm=="sparse_telemetry"));c.to(a.device);sync()
from ziwago.core.synapse import GenesisSynapse
synapses=[];visited=set()
def collect(obj):
    if id(obj) in visited:return
    visited.add(id(obj))
    if isinstance(obj,GenesisSynapse):synapses.append(obj);return
    if isinstance(obj,dict):
        for v in obj.values():collect(v)
    elif isinstance(obj,(list,tuple)):
        for v in obj:collect(v)
    elif hasattr(obj,"__dict__") and type(obj).__module__.startswith("ziwago."):
        for v in vars(obj).values():collect(v)
for col in c.moe_cortex.columns:collect(col)
assert synapses
if a.arm=="dense":
    for syn in synapses:syn.use_csr_gpu=False
if a.arm in ("sparse","sparse_telemetry"):
    c.moe_cortex.sparse_mesh_projection=True;c.moe_cortex.synaptic_mesh.vectorize_learn_ticks=True
if a.arm.startswith("pv"):
    gain={"pv01":.1,"pv05":.5,"pv15":1.5,"pv3":3.}[a.arm]
    for col in c.moe_cortex.columns:col.feedforward_pv_gain=gain
c.dialogue_writes_enabled=False;c.online_learning_enabled=False
loop=c.spiking_language_loop; assert c.life.cfg.ticks_per_token==4
prompts=['A copper lantern rests beside a blue cup.','The blue cup rests beside a copper lantern.','Three birds circle an empty garden.','A small bridge crosses the quiet stream.','The warm stone cools beneath the stars.','A distant bell rings across the valley.','The green leaf falls onto the path.','Two waves meet near the shore.']
ids=[c.encode_text(s) for s in prompts];candidate_ids=sorted(set(t for row in ids for t in row)|{c.eos_token_id});loop.ensure_tokens(candidate_ids)
assert loop.token_ids==candidate_ids and loop.w_projector.shape[1]==len(candidate_ids)
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
emit({'stage':'initialized','arm':a.arm,'synapse_count':len(synapses),'csr_true':sum(bool(getattr(y,'use_csr_gpu',True)) for y in synapses),'sparse_mesh':bool(getattr(c.moe_cortex,'sparse_mesh_projection',False)),'vectorize_learn_ticks':bool(getattr(c.moe_cortex.synaptic_mesh,'vectorize_learn_ticks',False)),'ff_pv_gain':float(getattr(c.moe_cortex.columns[0],'feedforward_pv_gain',0.0)),'collect_telemetry':bool(c.collect_telemetry),'init_s':time.perf_counter()-t,'rss_mib':rss(),'vocab_size':c.vsa_encoder.vocab_size,'active_candidate_count':len(candidate_ids),'native_ticks_per_token':c.life.cfg.ticks_per_token,'stock_cm':float(c.moe_cortex.columns[0].pyr.cfg.c_m),'stock_refractory':int(c.moe_cortex.columns[0].pyr.cfg.refractory),'stock_stochastic':bool(c.moe_cortex.columns[0].pyr.cfg.stochastic),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None})

raster_log=[];mesh_log=[];feature_log=[];scores_log=[];routes_log=[]
def window(i,record=True):
    x=c.compute_stimulus_vec64(ids[i%len(ids)])
    before=int(c.moe_cortex.global_clock_tick)
    sync();start=time.perf_counter();out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False);out.language_onset=True;scores=loop.predict(out,loop.token_ids);sync();elapsed=time.perf_counter()-start
    frames=out.zone_event_frames;assert len(frames)==4 and int(c.moe_cortex.global_clock_tick)-before==4 and int(c.chemistry.tick)==int(c.moe_cortex.global_clock_tick)
    rows=[]
    if record:
        feature_log.append(loop.last_features.detach().cpu().numpy().copy()); scores_log.append(scores.detach().cpu().numpy().copy())
    for f in frames:
        spike=f.spikes_by_zone.ne(0); active=list(f.active_zone_ids); n=int(spike[active].sum()) if active else 0; all_n=int(spike.sum()); winners=int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None
        if record:
            raster_log.append(spike.detach().cpu().numpy().copy());mesh_log.append(f.mesh_final_source.detach().cpu().numpy().copy());routes_log.append(active)
        rows.append({'tick':int(f.tick_id),'active_zones':active,'active_cells':len(active)*a.width,'total_cells':a.zones*a.width,'active_spikes':n,'all_zonal_spikes':all_n,'mesh_final_zonal_winners':winners,'peak_active_zone_fraction':max((float(spike[j].float().mean()) for j in active),default=0.)})
    return {'prompt_index':i%len(ids),'native_token_ids':ids[i%len(ids)],'elapsed_s':elapsed,'eventful':bool(loop.last_spike_nonzero),'finite_scores':bool(scores.numel()==len(candidate_ids) and torch.isfinite(scores).all()),'selected_token_if_event':int(loop.token_ids[int(scores.argmax())]) if loop.last_spike_nonzero else None,'frames':rows}
with torch.no_grad():
    warm=window(0,False);emit({'stage':'warm','window':warm,'rss_mib':rss()})
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
    all_rows=[]
    for r in range(a.repeats):
        rows=[window(i) for i in range(a.windows)];all_rows+=rows;emit({'stage':'repeat','repeat':r,'windows':[[w['prompt_index'],round(w['elapsed_s'],8),w['eventful'],w['finite_scores'],w['selected_token_if_event'],[[f['tick'],f['active_zones'],f['active_spikes'],f['all_zonal_spikes'],f['mesh_final_zonal_winners'],f['peak_active_zone_fraction']] for f in w['frames']]] for w in rows],'window_keys':['prompt_index','elapsed_s','eventful','finite_scores','selected_token_if_event','frames'],'frame_keys':['tick','active_zones','active_spikes','all_zonal_spikes','mesh_final_zonal_winners','peak_active_zone_fraction'],'rss_mib':rss(),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None})
physical=[f for row in all_rows for f in row['frames']]; active=sum(x['active_cells'] for x in physical);total=sum(x['total_cells'] for x in physical)
emit({'stage':'summary','arm':a.arm,'windows':len(all_rows),'physical_ticks':len(physical),'eventful':sum(r['eventful'] for r in all_rows),'finite':sum(r['finite_scores'] for r in all_rows),'median_ms_per_physical_tick':statistics.median(r['elapsed_s']*250 for r in all_rows),'active_cell_spike_fraction':sum(f['active_spikes'] for f in physical)/active if active else None,'whole_network_spike_fraction':sum(f['all_zonal_spikes'] for f in physical)/total,'unique_active_zones':sorted({z for f in physical for z in f['active_zones']}),'peak_active_zone_fraction':max(f['peak_active_zone_fraction'] for f in physical),'burst_zone_gt50_ticks':sum(f['peak_active_zone_fraction']>.5 for f in physical),'zero_final_mesh_ticks':sum(f['mesh_final_zonal_winners']==0 for f in physical),'rss_mib':rss(),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,'limitations':'fresh untrained full native constructor, original text, public BPE,  selective candidate readout, native sensory windows not autonomous free language, repeat is continued state not independent seed; no checkpoint or training'})
# Original numeric traces are retained locally on the disposable runtime for in-host comparisons.
np.savez_compressed(f"/tmp/phase6-native-{a.seed}-{a.device}-{a.arm}.npz",raster=np.stack(raster_log),mesh=np.stack(mesh_log),features=np.stack(feature_log),scores=np.stack(scores_log),routes=np.array(routes_log,dtype=np.int64),pred=np.array([r['selected_token_if_event'] if r['selected_token_if_event'] is not None else -1 for r in all_rows]),event=np.array([r['eventful'] for r in all_rows]))
if a.profile and a.device=='cuda':
    try:
        from torch.profiler import profile,ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False) as prof:
            with torch.no_grad():window(1,False)
        stats=prof.key_averages(); ordered=sorted(stats,key=lambda k:k.self_cpu_time_total,reverse=True)
        def line(k):return {'name':k.key,'calls':k.count,'self_cpu_us':k.self_cpu_time_total,'self_device_us':getattr(k,'self_device_time_total',0)}
        emit({'stage':'profile','note':'single extra window, profiler overhead; summed self-device timings are not wall-clock utilization','self_cpu_total_us':sum(k.self_cpu_time_total for k in stats),'self_device_total_us':sum(getattr(k,'self_device_time_total',0) for k in stats),'top_cpu':[line(k) for k in ordered[:12]],'top_device':[line(k) for k in sorted(stats,key=lambda k:getattr(k,'self_device_time_total',0),reverse=True)[:12]]})
    except Exception as e:emit({'stage':'profile','error':type(e).__name__+': '+str(e)})
c.close()
