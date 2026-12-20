"""Matched route membership, four training interventions, named state reversion."""
from run_localization_20 import *
from ziwago.scco.state_coupling import state_bank,state_transplant,head_only_update
ROUTE=[0,1,2]
MODES21=('exposure','head_only','local_only','joint')

def make(seed):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False
    c.spiking_language_loop.ensure_tokens(IDS);return c

def collect21(c,origin,rows,states=None,names=()):
    c.load_runtime_state(origin,remove_missing_attributes=True)
    try:
        if names:state_transplant(c,states,names)
        c.learning_enabled=False;c.life.training_active=False
        logits=[];zone=[];mesh=[];encoded=[];awake=0
        for k,cue in rows:
            out=c.life.present(c,cue,plastic_override=False,route_lock_ids=ROUTE)
            logits.append(c.spiking_language_loop.predict(out,IDS).detach().clone())
            fs=out.zone_event_frames;assert len(fs)==12
            zone.append(torch.stack([f.spikes_by_zone.float().mean(1).flatten() for f in fs]).flatten())
            mesh.append(torch.stack([f.mesh_activity.float().mean(0) for f in fs]).flatten())
            encoded.append(c.spiking_language_loop.last_features.clone());awake+=int(c.chemistry.phase=='awake')
        return dict(logits=torch.stack(logits),zone=torch.stack(zone),mesh=torch.stack(mesh),encoded=torch.stack(encoded),y=torch.tensor([k for k,_ in rows]),awake=awake)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        assert differences(origin,c.export_runtime_state())==[]

def run21(seed):
    c=make(seed);fresh=c.export_runtime_state();initial=bank(c);sb=state_bank(c)
    train,held=dataset(seed);fit_rows=train[48:];train=train[:48]
    result={}; origins={}; outputs={}
    for mode in MODES21:
        c.load_runtime_state(fresh,remove_missing_attributes=True)
        local=mode in ('local_only','joint');loss=[];correct=0
        for k,cue in train:
            out=c.life.present(c,cue,plastic_override=local,route_lock_ids=ROUTE)
            scores=c.spiking_language_loop.predict(out,IDS);correct+=int(int(scores.argmax())==k)
            if mode=='joint':loss.append(c.spiking_language_loop.learn(out,k,IDS)['loss'])
            elif mode=='head_only':loss.append(head_only_update(c.spiking_language_loop,c.spiking_language_loop.last_features,k))
            else:loss.append(float(-scores.log_softmax(0)[k]))
            assert c.chemistry.phase=='awake'
        origin=c.export_runtime_state();origins[mode]=origin
        changes=change_report(initial,bank(c));phys=state(c)
        f=collect21(c,origin,fit_rows);t=collect21(c,origin,held);outputs[mode]=t
        result[mode]=dict(train_accuracy=correct/48,train_nll=float(np.mean(loss)),changes=changes,phys=phys,native=report(t),probes={k:probe(f,t,k) for k in ('zone','mesh','encoded')})
        print(seed,mode,'native',result[mode]['native']['correct'],'mesh probe',result[mode]['probes']['mesh']['accuracy'],flush=True)
    # Compare head-only/exposure body event arrays to detect head feedback or routing differences.
    same={k:torch.equal(outputs['head_only'][k],outputs['exposure'][k]) for k in ('zone','mesh','encoded')}
    origin=origins['joint']; interventions={}
    for name in (*sb,'all_named'):
        names=tuple(sb) if name=='all_named' else (name,)
        t=collect21(c,origin,held,sb,names);f=collect21(c,origin,fit_rows,sb,names)
        interventions[name]=dict(native=report(t,outputs['joint']),probes={k:probe(f,t,k) for k in ('zone','mesh','encoded')})
        print(seed,'reset',name,interventions[name]['native']['correct'],interventions[name]['probes']['mesh']['accuracy'],flush=True)
    return dict(seed=seed,modes=result,interventions=interventions,head_exposure_equal=same,train_ticks=4*48*12,virtual_ticks=(4+len(interventions))*(24+36)*12,exact_restore_sequences=2*(4+len(interventions)))

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(run21,[3907,4001,4111]))
    (ROOT/'results'/'state_coupled_21.json').write_text(json.dumps(dict(runs=r,note='Forced same three active expert IDs, not same gating weights. Head-only exact projector update, local-only unsupervised native tick learning, joint native supervised learn. State interventions are virtual partial resets, not physiological recovery. No SEM takeover.'),indent=2,allow_nan=False))
