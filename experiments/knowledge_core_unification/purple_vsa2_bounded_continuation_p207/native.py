import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_population_corrected_train_p190.native import run as train
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(10949,10957)
def hash_tensor(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(core,seed,torch):
    reference=json.loads((Path(__file__).parent.parent/'purple_vsa2_population_corrected_train_p190'/f'p190-{seed}-corrected.json').read_text())['seeds'][str(seed)]
    checkpoint=Path('/tmp')/f'p207-local-replay-{seed}.pt'
    if checkpoint.exists():
        payload=torch.load(checkpoint,weights_only=False);assert payload['seed']==seed;core.load_runtime_state(payload['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(payload['torch']);np.random.set_state(payload['numpy']);random.setstate(payload['python']);replay=payload['receipt'];assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==payload['pin']
    else:
        replay=train(core,seed,'corrected',torch)
    assert replay['milestones']==reference['milestones'] and replay['training_ticks']==reference['training_ticks'] and replay['evaluation_ticks']==reference['evaluation_ticks'] and replay['corrected_local_calls']==reference['corrected_local_calls']
    if not checkpoint.exists():
        temp=checkpoint.with_suffix('.tmp');torch.save(dict(seed=seed,state=core.export_runtime_state(),torch=torch.random.get_rng_state(),numpy=np.random.get_state(),python=random.getstate(),receipt=replay,pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))),temp);temp.replace(checkpoint)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();cls=type(core);orig=cls._language_token_distribution;records=[]
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    def wrapped(self,q,prefix,pos,*args,**kw):
        ids,logits,out,l5=orig(self,q,prefix,pos,*args,**kw)
        if self is core:
            fs=tuple(out.zone_event_frames);d=out.dwell_telemetry or {};presented=getattr(out,'presented_input',None);loop=self.spiking_language_loop;mask=lambda f:loop._final_zonal_source_mask(f);frames=[dict(tick=int(f.tick_id),source=hash_tensor(f.mesh_final_source),raster=hash_tensor(f.spikes_by_zone),event=bool(mask(f).any())) for f in fs];records.append(dict(pos=int(pos),prefix=list(prefix),q=hash_tensor(q),input=hash_tensor(presented) if isinstance(presented,torch.Tensor) else None,logits=hash_tensor(logits),candidate_count=len(ids),argmax=int(ids[int(logits.argmax())]) if len(ids) else None,event=bool(loop.last_spike_nonzero),frames=frames,recovery=d.get('recovery_windows',[]),extra=d.get('recovery_extra_windows_used',0),actual_ticks=len(fs)))
        return ids,logits,out,l5
    queries=dict(new=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T],new_held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES]+[(HELD_T[1].format(b,a),label) for a,b,label in STATES],old=OLD,old_held=OLD_HELD);out=[];ticks=0;parity=0;ordinary_no_regress=0
    cls._language_token_distribution=wrapped
    try:
        for group,rows in queries.items():
            for i,(prompt,target) in enumerate(rows):
                row=dict(group=group,source=sha256(prompt.encode()).hexdigest(),target=core.encode_text(target),arms={});base_row=replay['milestones'][-1]['groups'][group][i]
                for cap in (0,1,2):
                    restore();records.clear();start=int(core.chemistry.tick)
                    with core.evaluation_context():
                        r=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False,mesh_recovery_extra_windows=cap)
                        n=int(core.chemistry.tick)-start
                    ticks+=n;ids=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));rec=dict(ids=ids,eos=eos,correct=ids==row['target'] and eos,finish=r.get('generation_finish_reason'),ticks=n,windows=list(records),recovery=r.get('mesh_recovery',{}));row['arms'][str(cap)]=rec;assert all(w['extra']<=cap for w in records)
                    if cap==0:assert (ids,eos,rec['finish'],n)==(base_row['free_ids'],base_row['free_eos'],base_row['finish'],base_row['free_physical_ticks'])
                    else:
                        # Compare only the unchanged causal prefix before any extra window.
                        for b,x in zip(row['arms']['0']['windows'],records):
                            if b['prefix']!=x['prefix']:break
                            if not b['event'] or x['extra']:break
                            assert b['q']==x['q'] and b['input']==x['input'] and b['logits']==x['logits'] and b['frames']==x['frames'];parity+=1
                        if row['arms']['0']['correct']:ordinary_no_regress+=1;assert rec['correct']
                out.append(row);print(seed,group,i,[(c,a['ids'],a['eos'],a['correct'],a['ticks']) for c,a in row['arms'].items()],flush=True)
    finally:cls._language_token_distribution=orig;restore()
    return dict(seed=seed,training_ticks=replay['training_ticks'],replay_evaluation_ticks=replay['evaluation_ticks'],evaluation_ticks=ticks,exact_replay=True,ordinary_event_parity=parity,ordinary_correct_no_regress=ordinary_no_regress,rows=out)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P207_bounded_continuation',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
