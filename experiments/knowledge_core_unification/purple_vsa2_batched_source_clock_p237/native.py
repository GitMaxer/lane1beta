import argparse,json,random,copy,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from .batch import source_clock_batch
from ..purple_vsa2_source_clock_receiver_p222.load import patched_module
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11623,11633)
TEXTS=('Talia called Nora by phone.','Lucian was named by Mila with a nickname.','Mara greeted Ellis this morning.','The lamp identified as quartz has a recorded color.','What color was assigned to obsidian?','The book was given by Ari to Zara.','Ruth helped Hector to read the map.','The trend is rising and the warning is low.')
def run(core,seed,torch):
    se=patched_module();core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False;loop=core.spiking_language_loop;loop.select_onset_code('source-clock')
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    results=[]
    for t in (4,8,12):
        samples=[]
        for text in TEXTS:
            restore();loop=core.spiking_language_loop;q=core.compute_stimulus_vec64(core.encode_text(text));fs=[]
            for i in range(t):out=core._single_tick_cortical_step(q,hippocampal_learning_override=False);fs.extend(out.zone_event_frames)
            ticks+=t;out=copy.copy(out);out.zone_event_frames=tuple(fs);out.language_onset=True;native=loop.cortical_features(out);a,src,ff,sp=se.packets(fs);clock=torch.tensor([f.tick_id for f in fs]);samples.append((a,src,ff,sp,clock,native[384:512].clone(),bool(loop.last_spike_nonzero)))
        E,T=loop.mesh_vector_encoder,loop.temporal_encoder
        for b in (2,4,8):
            a,s,ff,sp,clock,ref=tuple(torch.stack([x[k] for x in samples[:b]]) for k in range(6));ev=torch.tensor([x[6] for x in samples[:b]]);times={'scalar':[],'batch':[]};rng=random.Random(seed+t+b)
            for i in range(9):
                order=list(times);rng.shuffle(order)
                for k in order:
                    start=time.perf_counter()
                    if k=='scalar':left=torch.stack([se._source_clock_population(a[i],s[i],ff[i],tuple(map(int,clock[i].tolist())),E,T) for i in range(b)])
                    else:right=source_clock_batch(a,s,ff,sp,clock,E,T)
                    times[k].append(time.perf_counter()-start)
                assert torch.allclose(left,right,atol=1e-5,rtol=1e-5)
            right=se._population_normalize(right);mx=float((ref-right).abs().max());assert mx<1e-5 and not right[~ev].any()
            for ss,pps,tt in ((s,torch.zeros_like(sp),clock),(s,sp,clock.flip(1))):
                if bool(ev.any()) or tt is not clock:
                    try:source_clock_batch(a,ss,ff,pps,tt,E,T)
                    except ValueError:pass
                    else:raise AssertionError('malformed packet admitted')
            med={k:statistics.median(v) for k,v in times.items()};results.append(dict(batch=b,dwell=t,eventful=int(ev.sum()),forward_max=mx,scalar_difference=float((se._population_normalize(left)-right).abs().max()),times=med,ratio=med['scalar']/med['batch'],weighted_scratch_bytes=b*t*a.shape[-1]*E.shape[1]*a.element_size(),zone_scratch_bytes=b*t*ff.shape[2]*E.shape[1]*a.element_size()));print(seed,results[-1],flush=True)
    restore();return dict(seed=seed,ticks=ticks,rows=results,gate=all(r['ratio']>=1.2 for r in results if r['batch']==8))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P237_batched_source_clock',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
