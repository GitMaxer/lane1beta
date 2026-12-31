import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,HELD_T,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.flat import ExternalEvaluationBackupCache
SEEDS=(11539,11549)
def run(core,seed,torch):
    core.online_learning_enabled=False;core.external_online_learning_allowed=False;loop=core.spiking_language_loop;loop.projector_optimizer='sgd';train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];held=[(HELD_T[0].format(a,b),label) for a,b,label in STATES];queries=OLD+OLD_HELD+tuple(held);ticks=0;evalticks=0
    def wave(rows,i):
        nonlocal ticks
        pairs=[TokenizedDialogPair('p233-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)];start=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');ticks+=int(core.chemistry.tick)-start
    for i,rows in enumerate((OLD,OLD,train),1):wave(rows,i)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def rngpin():
        n=np.random.get_state();return (sha256(repr(random.getstate()).encode()).hexdigest(),sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
    def direct(rows,cache,strict):
        cls=type(core);orig=cls.evaluation_context;pin=digest();rp=rngpin();out=[]
        def ctx(self,*args,**kw):
            if self is core:
                assert not kw.get('external_backup_cache');kw['external_backup_cache']=cache;kw['strict_content']=strict
            return orig(self,*args,**kw)
        cls.evaluation_context=ctx
        try:
            for prompt,target in rows:
                assert digest()==pin and rngpin()==rp;teacher=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True)
                if teacher.get('available'):
                    t=teacher['token_rank_trace'][0];term=teacher.get('termination',{});teach=dict(event=t['mesh_event_available'],target_rank=t['target_rank_in_evaluated_distribution'],candidate_count=t['candidate_count'],top1=t['correct_top1'],eos=term.get('correct'),physical_ticks=teacher.get('measured_physical_ticks',0))
                else:teach=dict(available=False,reason=teacher.get('reason'),physical_ticks=0)
                assert digest()==pin and rngpin()==rp;start=int(core.chemistry.tick)
                with core.evaluation_context():
                    resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);nt=int(core.chemistry.tick)-start
                assert digest()==pin and rngpin()==rp;exp=core.encode_text(target);actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));out.append(dict(source=sha256(prompt.encode()).hexdigest(),target=exp,teacher=teach,free_ids=actual,free_eos=eos,free_correct=actual==exp and eos,finish=resp.get('generation_finish_reason'),free_physical_ticks=nt))
        finally:cls.evaluation_context=orig
        return out
    order=['baseline','cache','strict'];random.Random(seed).shuffle(order);results={};values={};caches={}
    for mode in order:
        start=time.perf_counter();pin=digest();rp=rngpin()
        if mode=='baseline':v=test_rows(core,queries,torch);meta={}
        else:
            ca=ExternalEvaluationBackupCache();caches[mode]=ca;v=direct(queries,ca,mode=='strict');meta=dict(hits=ca.hits,misses=ca.misses,bytes_written=ca.bytes_written)
        elapsed=time.perf_counter()-start;assert digest()==pin and rngpin()==rp;values[mode]=v;results[mode]=dict(seconds=elapsed,**meta);evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for q in v);print(seed,mode,results[mode],flush=True)
    assert values['baseline']==values['cache']==values['strict'];ca=caches['cache'];before_miss=ca.misses;wave(OLD,4);pin=digest();rp=rngpin();v=direct(queries[:1],ca,False);evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for q in v);assert ca.misses>before_miss;ref=test_rows(core,queries[:1],torch);evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for q in ref);assert v==ref
    # Exceptional no-write actual physical tick must restore with existing cache.
    try:
        with core.evaluation_context(external_backup_cache=ca):
            core._single_tick_cortical_step(core.compute_stimulus_vec64(core.encode_text(queries[0][0])),hippocampal_learning_override=False);evalticks+=1;raise RuntimeError('intentional rollback test')
    except RuntimeError as e:assert str(e)=='intentional rollback test'
    assert digest()==pin and rngpin()==rp
    for c in caches.values():c.close()
    return dict(seed=seed,training_ticks=ticks,evaluation_ticks=evalticks,results=results,rows=values['baseline'],order=order,cache_invalidation=True,exception_rollback=True,gate=results['baseline']['seconds']/results['cache']['seconds']>=1.2)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P233_native_eval_cache',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
