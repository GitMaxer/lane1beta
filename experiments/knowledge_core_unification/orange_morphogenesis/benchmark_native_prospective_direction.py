"""M240 real native free direction response from *learned prospective M*.
FIT fields are actor-cross-fitted physical predictions, HELD fields only
past .5s. Observed later yaw sign trains SLL through true native credit;
no label enters rich field, no answer map or logits. Identical 64D query,
full 50257 vocab, actual/zero/opposite/deranged source M at frozen Θ.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_prospective_field_probe import source_fields,select_panels
from .physical_branch_chart import PhysicalBranchChart
from .local_dendritic_intervention import pin
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

def run(core,seed,X,Y,B,G,mode):
    m=source_fields(seed,X,Y,B,G);fi,he=m['fi'],m['he']
    train=select_panels(seed+23900,Y,G,fi,12);test=select_panels(seed+23901,Y,G,he,4)
    if len(train)<12 or len(test)<4:return dict(seed=seed,qualified=False,counts=[len(train),len(test)])
    rng=np.random.default_rng(seed+240000);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced')
    chart=PhysicalBranchChart(seed+225031)
    if mode=='aligned14':
        V=m['bases']['reliable'];fields=(m['pred']@V)@chart.embedding.T;sham=(m['sham']@V)@chart.embedding.T
    else:fields=m['pred']@P.T;sham=m['sham']@P.T
    assert np.max(abs(P.T@P-np.eye(47)))<1e-12
    bound=float(np.quantile(np.linalg.norm(fields[fi],axis=1),.9))
    prompt='What will be the direction of rotation?';sids=core.encode_text(prompt)
    texts={-1:'negative rotation',1:'positive rotation'};targets={s:core.encode_text(t) for s,t in texts.items()};assert all(len(z)==2 for z in targets.values())
    columns=core.moe_cortex.columns;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    def rich(v):
        n=float(np.linalg.norm(v))
        for c in columns:
            d=c.dendrite;x=torch.as_tensor(v,dtype=d.w_syn.dtype,device=d.w_syn.device);d.set_rich(x,absent=n<=1e-12);d.gain=max(1e-8,2.*min(n/max(bound,1e-12),1.))
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.as_tensor(fields[train[0]],dtype=c.dendrite.w_syn.dtype),seed=seed+240031+k,gain=2.)
        if mode=='aligned14':chart.configure(d,k,norm=1.25)
        c.dendrite=d
    fixed=[pin(c.dendrite.w_syn) for c in columns]
    def learning(enabled):
        core.learning_enabled=enabled;core.life.learning_enabled=enabled;core.spiking_language_loop.learning_enabled=enabled
    learning(False);rich(np.zeros(256));warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    learning(True);training=[]
    for wave,final in enumerate((False,False,False,True,True),1):
        up=events=0;t0=int(core.chemistry.tick)
        for i in rng.permutation(train):
            rich(fields[i]);sign=1 if Y[i,-1]>0 else -1
            r=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('KIT-prospective-physical-rotation',list(sids),list(targets[sign]),quality_reward_hint=2.8,is_final=final)],wave_idx=wave,training_modules=('spiking',))
            up+=int(r.get('spiking_token_updates',0));events+=int(r.get('spiking_mesh_winner_tokens',0))
        assert fixed==[pin(c.dendrite.w_syn) for c in columns]
        training.append(dict(wave=wave,final=final,updates=up,mesh_events=events,physical_ticks=int(core.chemistry.tick)-t0));print(seed,mode,training[-1],flush=True)
    learning(False);assert len(core.spiking_language_loop.token_ids)==50257
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();owners=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    trials=[]
    try:
        # FIT source checks plus all independent held actors; opposite source
        # only a deliberately mismatched audit arm, not lookup in real query.
        sample=list(test)+[next(i for i in train if Y[i,-1]<0),next(i for i in train if Y[i,-1]>0)]
        for i in sample:
            sign=1 if Y[i,-1]>0 else -1;op=next(j for j in test if np.sign(Y[j,-1])==-sign)
            f={'actual':fields[i],'zero_m':np.zeros(256),'opposite_m':fields[op],'source_mispaired':sham[i]}
            row=dict(split='held' if i in test else 'fit',expected=texts[sign],predicted_numeric_sign_correct=bool(np.sign(m['pred'][i,-1])==sign),responses={})
            for name,v in f.items():
                restore();rich(v);r=core.pure_neural_generate_response(prompt,max_tokens=5,use_ngrams=False,enable_multi_hop=False,release_adaptation=False)
                ans=r.get('pure_weight_generated_response','').strip().lower();row['responses'][name]=dict(text=ans,exact=ans==texts[sign],opposite_exact=ans==texts[-sign],finish=r.get('generation_finish_reason'),eos=bool(r.get('eos_selected',False)))
                assert fixed==[pin(c.dendrite.w_syn) for c in columns]
            trials.append(row);print(seed,mode,'audit',len(trials),row['split'],row['expected'],{k:v['text'] for k,v in row['responses'].items()},flush=True)
        return dict(seed=seed,mode=mode,qualified=True,train=len(train),held=len(test),groups=m['groups'],lambda_=m['lambda_'],training=training,full_vocab=len(core.spiking_language_loop.token_ids),warm_spikes=warm,results=trials,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=217101);p.add_argument('--mode',choices=('full47','aligned14'),default='full47');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,X,Y,B,G,a.mode)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='native prospective M free generation, physical forecast from earlier .5s only, FIT actor-crossfit source field, later measured yaw label native training, full vocabulary, controls actual/zero/opposite/source deranged; no output injection',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')
