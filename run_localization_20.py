"""Matched-state native parameter reversion, fresh-origin transplantation, held-out diagnostic probes."""
from run_consolidation_14 import *
from ziwago.scco.memory_localization import bank,transplant,change_report
from ziwago.scco.language_probe import fit_linear,metrics

def collect(c,origin,source,names,rows):
    c.load_runtime_state(origin,remove_missing_attributes=True)
    try:
        transplant(c,source,names)
        c.learning_enabled=False;c.life.training_active=False
        logits=[];zone=[];mesh=[];encoded=[];awake=0
        for k,cue in rows:
            out=c.life.present(c,cue,plastic_override=False)
            logits.append(c.spiking_language_loop.predict(out,IDS).detach().clone())
            fs=out.zone_event_frames;assert len(fs)==12
            zone.append(torch.stack([f.spikes_by_zone.float().mean(1).flatten() for f in fs]).flatten())
            mesh.append(torch.stack([f.mesh_activity.float().mean(0) for f in fs]).flatten())
            encoded.append(c.spiking_language_loop.last_features.clone())
            awake+=int(c.chemistry.phase=='awake')
        return dict(logits=torch.stack(logits),zone=torch.stack(zone),mesh=torch.stack(mesh),encoded=torch.stack(encoded),y=torch.tensor([k for k,_ in rows]),awake=awake)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        assert differences(origin,c.export_runtime_state())==[]

def report(data,base=None):
    x=data['logits'];y=data['y'];m=metrics(x,y);m.update(correct=int((x.argmax(1)==y).sum()),awake=data['awake'],predictions=x.argmax(1).tolist(),nll_each=(-x.double().log_softmax(1)[torch.arange(len(y)),y]).tolist(),zone_spikes=float(data['zone'].sum()),mesh_mass=float(data['mesh'].sum()))
    if base is not None:
        m.update(logit_max_delta=float((x-base['logits']).abs().max()),changed_answers=int((x.argmax(1)!=base['logits'].argmax(1)).sum()),zone_changed_windows=int((data['zone']!=base['zone']).any(1).sum()),mesh_changed_windows=int((data['mesh']!=base['mesh']).any(1).sum()))
    return m

def probe(fit,test,key):
    a,b=fit[key],test[key];mu=a.mean(0);sd=a.std(0,unbiased=False).clamp_min(.1)
    def z(x):return torch.cat((((x-mu)/sd).clamp(-8,8),torch.ones(len(x),1)),1)
    w=fit_linear(z(a),fit['y'],3,steps=150,l2=.1)
    return metrics(z(b)@w,test['y'])

def run(seed):
    c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.life.cfg.criticality_control_enabled=False
    c.spiking_language_loop.ensure_tokens(IDS)
    train,held=dataset(seed);fit_rows=train[48:];train=train[:48]
    fresh=c.export_runtime_state();initial=bank(c);train_losses=[];train_correct=0
    for k,cue in train:
        out=c.life.present(c,cue,plastic_override=True);assert c.chemistry.phase=='awake'
        train_correct+=int(int(c.spiking_language_loop.predict(out,IDS).argmax())==k)
        train_losses.append(c.spiking_language_loop.learn(out,k,IDS)['loss'])
    trained=c.export_runtime_state();learned=bank(c);names=tuple(initial);body=tuple(n for n in names if n!='head')
    print(seed,'trained',change_report(initial,learned),flush=True)
    full=collect(c,trained,initial,(),held);modes={'trained':report(full)}
    for n in names:modes['reset_'+n]=report(collect(c,trained,initial,(n,),held),full)
    modes['reset_body']=report(collect(c,trained,initial,body,held),full)
    modes['reset_all']=report(collect(c,trained,initial,names,held),full)
    virgin=collect(c,fresh,learned,(),held);modes['fresh']=report(virgin)
    for n,keys in [('fresh_head',('head',)),('fresh_decoder',('head','encoder')),('fresh_all',names)]:modes[n]=report(collect(c,fresh,learned,keys,held),virgin)
    probes={}
    for n,origin,ts in [('fresh',fresh,virgin),('trained',trained,full)]:
        f=collect(c,origin,initial,(),fit_rows);probes[n]={k:probe(f,ts,k) for k in ('zone','mesh','encoded')}
    c.load_runtime_state(trained,remove_missing_attributes=True);assert differences(trained,c.export_runtime_state())==[]
    result=dict(seed=seed,train_n=len(train),test_n=len(held),probe_fit_n=len(fit_rows),train_accuracy=train_correct/len(train),train_nll=float(np.mean(train_losses)),changes=change_report(initial,learned),modes=modes,probes=probes,training_ticks=576,virtual_ticks=(len(modes)*len(held)+2*len(fit_rows))*12,exact_restore=True)
    print(seed,'done',[(k,v['correct'],round(v['loss'],5)) for k,v in modes.items()],flush=True);return result
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(run,[3607,3719,3821]))
    (ROOT/'results'/'localization_20.json').write_text(json.dumps(dict(runs=r,note='Synthetic recognition, named parameter interventions, no sleep or SEM. Fresh-origin and trained-origin branches preserve their respective dynamic state. Probes independent diagnostic heads trained on unused samples. No claim of exhaustive localization.'),indent=2,allow_nan=False))
