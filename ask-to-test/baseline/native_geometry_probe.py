"""Fresh native Flat, real GPT-2 BPE/VSA, no checkpoint or training.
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

p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--zones',type=int,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,default=71);p.add_argument('--repeats',type=int,default=2);p.add_argument('--windows',type=int,default=8);a=p.parse_args()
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
emit({'stage':'start','zones':a.zones,'width':a.width,'device':a.device,'seed':a.seed,'torch':torch.__version__,'threads':torch.get_num_threads(),'asset_sha256':file_sha,'rss_mib':rss(),'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None})
t=time.perf_counter();c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation="coincidence",collect_telemetry=False);c.to(a.device);sync()
c.dialogue_writes_enabled=False;c.online_learning_enabled=False
loop=c.spiking_language_loop; assert c.life.cfg.ticks_per_token==4
prompts=['A copper lantern rests beside a blue cup.','The blue cup rests beside a copper lantern.','Three birds circle an empty garden.','A small bridge crosses the quiet stream.','The warm stone cools beneath the stars.','A distant bell rings across the valley.','The green leaf falls onto the path.','Two waves meet near the shore.']
ids=[c.encode_text(s) for s in prompts];candidate_ids=sorted(set(t for row in ids for t in row)|{c.eos_token_id});loop.ensure_tokens(candidate_ids)
assert loop.token_ids==candidate_ids and loop.w_projector.shape[1]==len(candidate_ids)
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
emit({'stage':'initialized','init_s':time.perf_counter()-t,'rss_mib':rss(),'vocab_size':c.vsa_encoder.vocab_size,'active_candidate_count':len(candidate_ids),'native_ticks_per_token':c.life.cfg.ticks_per_token,'stock_cm':float(c.moe_cortex.columns[0].pyr.cfg.c_m),'stock_refractory':int(c.moe_cortex.columns[0].pyr.cfg.refractory),'stock_stochastic':bool(c.moe_cortex.columns[0].pyr.cfg.stochastic),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None})

def window(i):
    x=c.compute_stimulus_vec64(ids[i%len(ids)])
    before=int(c.moe_cortex.global_clock_tick)
    sync();start=time.perf_counter();out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False);out.language_onset=True;scores=loop.predict(out,loop.token_ids);sync();elapsed=time.perf_counter()-start
    frames=out.zone_event_frames;assert len(frames)==4 and int(c.moe_cortex.global_clock_tick)-before==4 and int(c.chemistry.tick)==int(c.moe_cortex.global_clock_tick)
    rows=[]
    for f in frames:
        spike=f.spikes_by_zone.ne(0); active=list(f.active_zone_ids); n=int(spike[active].sum()) if active else 0; all_n=int(spike.sum()); winners=int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None
        rows.append({'tick':int(f.tick_id),'active_zones':active,'active_cells':len(active)*a.width,'total_cells':a.zones*a.width,'active_spikes':n,'all_zonal_spikes':all_n,'mesh_final_zonal_winners':winners,'peak_active_zone_fraction':max((float(spike[j].float().mean()) for j in active),default=0.)})
    return {'prompt_index':i%len(ids),'native_token_ids':ids[i%len(ids)],'elapsed_s':elapsed,'eventful':bool(loop.last_spike_nonzero),'finite_scores':bool(scores.numel()==len(candidate_ids) and torch.isfinite(scores).all()),'selected_token_if_event':int(loop.token_ids[int(scores.argmax())]) if loop.last_spike_nonzero else None,'frames':rows}
with torch.no_grad():
    warm=window(0);emit({'stage':'warm','window':warm,'rss_mib':rss()})
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
    all_rows=[]
    for r in range(a.repeats):
        rows=[window(i) for i in range(a.windows)];all_rows+=rows;emit({'stage':'repeat','repeat':r,'windows':rows,'rss_mib':rss(),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None})
physical=[f for row in all_rows for f in row['frames']]; active=sum(x['active_cells'] for x in physical);total=sum(x['total_cells'] for x in physical)
emit({'stage':'summary','windows':len(all_rows),'physical_ticks':len(physical),'eventful':sum(r['eventful'] for r in all_rows),'finite':sum(r['finite_scores'] for r in all_rows),'median_ms_per_physical_tick':statistics.median(r['elapsed_s']*250 for r in all_rows),'active_cell_spike_fraction':sum(f['active_spikes'] for f in physical)/active if active else None,'whole_network_spike_fraction':sum(f['all_zonal_spikes'] for f in physical)/total,'unique_active_zones':sorted({z for f in physical for z in f['active_zones']}),'peak_active_zone_fraction':max(f['peak_active_zone_fraction'] for f in physical),'rss_mib':rss(),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,'limitations':'fresh untrained full native constructor, original text, public BPE,  selective candidate readout, native sensory windows not autonomous free language, repeat is continued state not independent seed; no checkpoint or training'})
c.close()
