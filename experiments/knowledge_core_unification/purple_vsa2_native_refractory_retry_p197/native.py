import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(10649,10739)
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES]
    ticks=0;eval_ticks=0
    def wave(rows,i,stage):
        nonlocal ticks
        pairs=[TokenizedDialogPair('p155-'+stage+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)];t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');ticks+=int(core.chemistry.tick)-t
    for i in range(1,17):
        wave(OLD,i,'old')
        if i in (2,4,8):
            q=test_rows(core,OLD,torch)+test_rows(core,OLD_HELD,torch);eval_ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in q)
    results=[]
    def evaluate(stage,rows):
        nonlocal eval_ticks
        base=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();cls=type(core.life);orig=cls.present;records=[]
        def restore(flag):
            core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin;core.life.dwell_refractory_continuation_enabled=flag
        def present(self,owner,x,*args,**kwargs):
            o=orig(self,owner,x,*args,**kwargs)
            if owner is core:
                d=o.dwell_telemetry or {};f=tuple(o.zone_event_frames);records.append(dict(allocated=d.get('allocated_ticks'),actual=d.get('actual_ticks'),stop=d.get('stop_reason'),retry=d.get('continuation_ticks',0),continuation_reason=d.get('continuation_reason'),continuation_evidence=d.get('continuation_evidence'),status=d.get('status'),first_valid_event_tick=d.get('first_valid_event_tick'),keys=sorted(d.keys()),zonal=[int((z.mesh_final_source>=0).sum()) for z in f],spikes=[int(z.spikes_by_zone.count_nonzero()) for z in f],ticks=[int(z.tick_id) for z in f],logitless_source_sha=sha256(b''.join(z.mesh_final_source.detach().cpu().contiguous().numpy().tobytes() for z in f)).hexdigest()))
            return o
        cls.present=present
        try:
            for i,(prompt,target) in enumerate(rows):
                row=dict(stage=stage,source=sha256(prompt.encode()).hexdigest(),target=core.encode_text(target),modes={})
                for flag in (False,True):
                    restore(flag);records.clear();start=int(core.chemistry.tick);T=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True);tt=int(T.get('measured_physical_ticks',0));teacher=list(records);eval_ticks+=tt;assert tt>=sum(w['actual'] or 0 for w in teacher)
                    restore(flag);records.clear();start=int(core.chemistry.tick)
                    with core.evaluation_context():
                        r=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False)
                        ft=int(core.chemistry.tick)-start
                    eval_ticks+=ft;assert ft>=sum(w['actual'] or 0 for w in records);out=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));row['modes']['on' if flag else 'off']=dict(free_ids=out,eos=eos,correct=out==row['target'] and eos,teacher_rank=T['token_rank_trace'][0]['target_rank_in_evaluated_distribution'] if T.get('available') else None,teacher_ticks=tt,free_ticks=ft,teacher_windows=teacher,free_windows=list(records))
                results.append(row);print(seed,stage,i,row['modes']['off']['correct'],row['modes']['on']['correct'],flush=True)
        finally:cls.present=orig;restore(False)
    evaluate('old16',OLD+OLD_HELD)
    for i in range(17,20):wave(train,i,'new')
    evaluate('new3',OLD+OLD_HELD+tuple(held))
    return dict(seed=seed,training_ticks=ticks,evaluation_ticks=eval_ticks,rows=results)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P197_native_refractory_retry',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
