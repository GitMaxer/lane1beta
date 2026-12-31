"""M315 isolate bulk lexical sensory-index compilation from the living Flat.
The ordinary full runtime snapshot restores pre-index memoization, telemetry,
RNG and state exactly. The detached 64D index remains, not the native cache.
Compare subsequent true cue+physical ticks with retained bulk cache; no
native serializer or source-gate change. Measure full snapshot export/restore.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL
from .flat_lexical_path_fixture import input_weights
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,vocab):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;fixed=input_weights(core)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    start_clock=int(core.chemistry.tick);root=core.export_runtime_state();rootpin=digest();rootcache=len(core._vec64_cache);start=time.perf_counter();keys=np.stack([core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(64).copy() for w in vocab]);compile_seconds=time.perf_counter()-start;bulk=core.export_runtime_state();bulkpin=digest();bulkcache=len(core._vec64_cache);assert int(core.chemistry.tick)==start_clock and input_weights(core)==fixed
    def restore(s,p):core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);assert digest()==p
    t=time.perf_counter();restore(root,rootpin);tx_seconds=time.perf_counter()-t;assert len(core._vec64_cache)==rootcache
    rng=np.random.default_rng(seed+315000);ii=list(map(int,rng.choice(len(vocab),8,replace=False)));results={};profiles={}
    for name,s,p in [('root',root,rootpin),('bulk',bulk,bulkpin)]:
        arm=[];et=[];lt=[];cache=[]
        for i in ii:
            t=time.perf_counter();core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);lt.append(time.perf_counter()-t);assert digest()==p;t=time.perf_counter();q=core.export_runtime_state();et.append(time.perf_counter()-t);cache.append(len(core._vec64_cache));assert data_sha256(q)==p
            x=core.compute_stimulus_vec64(core.encode_text(vocab[i]));np.testing.assert_array_equal(x.detach().float().cpu().numpy().reshape(64),keys[i]);sp=[];me=[];vol=[]
            for _ in range(8):
                v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().copy());me.append(v.mesh_activity.detach().float().cpu().numpy().copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in core.moe_cortex.columns]))
            arm.append((np.stack(sp),np.stack(me),np.stack(vol)))
        results[name]=arm;profiles[name]=dict(median_export=float(np.median(et)),median_restore=float(np.median(lt)),cache_entries=cache[0])
    exact=[all(np.array_equal(a,b) for a,b in zip(u,v)) for u,v in zip(results['root'],results['bulk'])];restore(root,rootpin);assert input_weights(core)==fixed and int(core.chemistry.tick)==start_clock;return dict(seed=seed,words=len(keys),compile_seconds=compile_seconds,transaction_restore_seconds=tx_seconds,root_exact=True,raw_key_exact=2*len(ii),physical_trajectories_exact=sum(exact),physical_trajectories=len(ii),physical_ticks=2*len(ii)*8,root_cache=rootcache,bulk_cache=bulkcache,profiles=profiles)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);_,_,vocab,_,_,_=source(a.assets);panels=[]
    for seed in (315101,315111,315121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,vocab);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='ordinary Flat detached sensory-index compilation transactional snapshot restore, physical parity and snapshot CPU time',source=WIKI_URL,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
