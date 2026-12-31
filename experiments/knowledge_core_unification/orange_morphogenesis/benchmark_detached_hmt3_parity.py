"""M444 actual HMT3 phase probe parity across shared and detached layouts.
Both use a small full Flat and real GPT2 source (untrained fixture). Explicit
controlled plane differential, not semantic role evidence or native gate.
Compare physical frame bytes and scores; exact rollback per layout.
"""
import argparse,importlib,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

def digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def run(seed,assets,detached):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);pkg='detached_hmt3'if detached else'ziwago.core';h=importlib.import_module(pkg+'.harmonic_microzones');a=importlib.import_module(pkg+'.adaptive_harmonic_morphogenesis');c=importlib.import_module(pkg+'.native_causal_resonance');n=importlib.import_module(('detached_hmt3'if detached else'ziwago.organism')+'.harmonic_native_probe')
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        enc=core.vsa_encoder;ids=tuple(map(int,rng.choice(enc.vocab_size,1024,replace=False)));table=h.compile_native_tokens(enc,ids);vocab=tuple(ids[:32]);core.spiking_language_loop.ensure_tokens(vocab);core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.spiking_language_loop.learning_enabled=False
        cues={i:core.compute_stimulus_vec64([i]).detach().float().clone()for i in vocab};warm=0
        for i in vocab[:16]:warm+=int(core._single_tick_cortical_step(cues[i],hippocampal_learning_override=False).zone_spikes.sum())
        receiver=n.capture_receiver(core,a.HarmonicGeometry.fixed().replace(2,1,7),owner_id='parity-'+str(seed),module_to_zone=(0,1)*4);m=seed%8;p=1;pair=np.array([.01,-.02]);d=receiver.maps[m,p]@pair;cue=cues[vocab[16]];cap=.03*float(torch.linalg.vector_norm(cue));scale=min(1.,cap/np.linalg.norm(d));pair*=scale;d*=scale
        act=c.PlaneAction(receiver.identity,receiver.owner,'controlled-parity',int(core.chemistry.tick),m,p,receiver.zones[m],pair,d,scale);anchor=capture_native_checkpoint(core);probe=n.run_probe(core,receiver,act,cue,disposable=True,language_onset=True);assert capture_native_checkpoint(core)==anchor and probe.base.identity==probe.sham.identity
        arms=[]
        for arm in(probe.base,probe.sham,probe.plus,probe.minus):
            arms.append(dict(cue=digest(arm.cue),scores=digest(arm.scores),vocabulary=arm.vocabulary,frames=[dict(tick=f.tick,active=f.active_zones,spikes=digest(f.zone_spikes),source=digest(f.final_source),activity=digest(f.activity),phase=f.phase,chem=f.chemical_sha if hasattr(f,'chemical_sha')else None,observed=f.observed_sha if hasattr(f,'observed_sha')else None)for f in arm.frames]))
        response=c.assess_probe(receiver,act,probe,target=vocab[17]);return dict(seed=seed,capture=len(ids),ids=digest(np.array(ids)),source=digest(table.bins),coords=digest(table.coordinates),receiver=receiver.identity,action=act.identity,arms=arms,warm_ticks=16,warm_spikes=warm,physical_test_ticks=4*len(probe.base.frames),rollback_exact=True,baseline_sham_exact=True,response=dict(status=response.status,margins=response.margins,odd=response.odd,curvature=response.curvature))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--detached',action='store_true');p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(444101,444111,444121):
        r=run(seed,args.assets.resolve(),args.detached);out.append(r);print(seed,r['response'],flush=True);args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
