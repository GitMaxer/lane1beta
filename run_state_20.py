"""I-20 supplementary 2x2 probe on parameter banks and dynamic origins.
Warm control sees the same stimuli without training, using native inference routing.
"""
from run_localization_20 import *

def cross(seed):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False;c.spiking_language_loop.ensure_tokens(IDS)
    train,held=dataset(seed);fit_rows=train[48:];train=train[:48]
    fresh=c.export_runtime_state();initial=bank(c)
    for k,cue in train:
        out=c.life.present(c,cue,plastic_override=True);c.spiking_language_loop.predict(out,IDS);c.spiking_language_loop.learn(out,k,IDS)
    trained=c.export_runtime_state();learned=bank(c);body=tuple(n for n in initial if n!='head')
    # Warm without native synaptic/decoder learning. This uses native inference routing.
    c.load_runtime_state(fresh,remove_missing_attributes=True);c.learning_enabled=False;c.life.training_active=False
    for k,cue in train:c.life.present(c,cue,plastic_override=False)
    warm=c.export_runtime_state();warm_bank=bank(c);warm_changes=change_report(initial,warm_bank)
    cases=[('fresh_learned',fresh,learned,body),('trained_initial',trained,initial,body),('warm_initial',warm,initial,body)]
    output={}
    for n,origin,src,keys in cases:
        f=collect(c,origin,src,keys,fit_rows);t=collect(c,origin,src,keys,held)
        output[n]=dict(probes={k:probe(f,t,k) for k in ('zone','mesh','encoded')},zone_spikes=float(t['zone'].sum()),mesh_mass=float(t['mesh'].sum()),awake_fit=f['awake'],awake_test=t['awake'])
        print(seed,n,[(k,round(v['accuracy']*36)) for k,v in output[n]['probes'].items()],flush=True)
    c.load_runtime_state(trained,remove_missing_attributes=True);assert differences(trained,c.export_runtime_state())==[]
    return dict(seed=seed,cases=output,warm_changes=warm_changes,training_ticks=576,warm_ticks=576,virtual_ticks=3*(len(fit_rows)+len(held))*12,exact_restore=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(cross,[3607,3719,3821]))
    (ROOT/'results'/'state_20.json').write_text(json.dumps(dict(runs=r,note='Same seeds and samples as primary, not independent replication. Fresh/trained parameter transplants exclude output head. Warm control is untrained inference route, so does not isolate routing from learning. Diagnostic probes fit 24 unused cue instances, evaluated on separate 36.'),indent=2,allow_nan=False))
