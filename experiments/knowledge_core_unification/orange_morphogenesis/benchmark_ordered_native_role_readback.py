"""M459: independent single-role acquisition then ordered native readback diagnostic.

Use pinned Blue source observations only as lesson labels. No joint prompt
or two-token target is trained; actual stock native clause splitting and
free generator decide whether the two acquired roles compose. Both orders
are evaluated with identical lexical constituents, complete GPT-2 vocabulary,
natural EOS and no target injection. This is a new bounded controlled owner,
not continuation of the archived owner's weights or HMT7 route qualification.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,lzma,random,time
from contextlib import nullcontext
from collections import defaultdict
from functools import wraps
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from .benchmark_factor_episode_composition import ARCHIVES
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .materialize_native_candidate import runtime_digest
from .ordered_native_role_readback import readback
LITERALS=(('amber','ivory','indigo'),('circle','triangle','square'),('delta','gamma','sigma'),('red','blue','green'),('north','south','east'))

def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else str(x).encode()).hexdigest()
def role_clause(v,i):
    a,b,c,d,e=(LITERALS[k][x]for k,x in enumerate(v))
    return f'Module {a} carries marker {b} in chamber {e} report first badge' if i==0 else f'Sensor {c} uses channel {d} in chamber {e} report second badge'

def design(path,seed):
    raw=Path(path).read_bytes();j=json.loads(lzma.decompress(raw))
    assert ARCHIVES[j['seed']]==sha(raw) and j['status']=='complete' and j['mode']=='geometry'
    candidates=defaultdict(dict)
    for r in j['cases']:
        if r['split']!='train':continue
        for role,code in enumerate(r['expected_factors'][0]):
            v=tuple(r['visible']);prompt=role_clause(v,role)
            proposal=dict(role=role,code=code,prompt=prompt,answer=r['teacher'].split()[role],context=v[4],source_case=r['key'])
            old=candidates[(role,code)].get(prompt)
            assert old is None or old['answer']==proposal['answer']
            candidates[(role,code)][prompt]=proposal
    train=[]
    for role,code in itertools.product(range(2),range(3)):
        ordered=sorted(candidates[role,code].values(),key=lambda r:sha((seed,r['prompt'])))
        first=ordered[0];second=next(r for r in ordered[1:]if r['context']!=first['context'])
        for idx,r in enumerate((first,second)):train.append(dict(r,key=f'train-{role}-{code}-{idx}'))
    assert len({r['prompt']for r in train})==12
    source={(r['role'],r['code']):r for r in train if r['key'].endswith('-0')}
    joints=[]
    for a,b in itertools.product(range(3),repeat=2):
        A,B=source[0,a],source[1,b]
        for order,pair in (('AB',(A,B)),('BA',(B,A))):
            prompt='; '.join(r['prompt']for r in pair)
            joints.append(dict(key=f'joint-{a}-{b}-{order}',prompt=prompt,answer=' '.join(r['answer']for r in pair),roles=[r['key']for r in pair],order=order))
    assert not ({r['prompt']for r in train}&{r['prompt']for r in joints})
    return train,joints,sha(raw)

def run(seed,assets,source,out,mode):
    train,joints,source_sha=design(source,seed)
    assert runtime_digest(Path.cwd())==('682fec6b5cbcf68491b84166a13e43f562bad154f22b6500392ebf67a77c1c44',245)
    for f,h in (('vocab.json',VOCAB_SHA),('merges.txt',MERGES_SHA)):verify(assets/'data/gpt2'/f,h)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,mode=mode,archive_sha=source_sha,status='initial',train=train,joint_design=joints,scope='independent single-role lessons then untrained AB/BA; full vocabulary and natural EOS; stock or existing Blue phase feature projection, no target injection')
    begun=time.monotonic()
    phase_receipts=[]
    if mode=='stock':scope=nullcontext()
    else:
        from ..blue_wave17_phase_isolation.projection import scoped
        scope=scoped(mode,seed+291,phase_receipts)
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False,sort_keys=True));tmp.replace(out)
    try:
      with scope:
        core.spiking_language_loop.ensure_tokens(list(range(50257)))
        assert tuple(core.spiking_language_loop.token_ids)==tuple(range(50257))
        core.configure_online_learning(enabled=False)
        for r in train+joints:
            q=core.encode_text(r['prompt']);ans=core.encode_text(r['answer'])
            assert len(ans)==len(r['answer'].split()) and not set(q)&set(ans)
        initial=int(core.chemistry.tick)
        for wave in range(3):
            rng=np.random.default_rng(seed+wave+500)
            sched=[train[i]for i in rng.permutation(len(train))]+[train[i]for i in rng.permutation(len(train))]
            pairs=[TokenizedDialogPair('orange-independent-role',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in sched]
            report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=('spiking','hippocampus','dendritic','onset'))
            result['train_ticks']=int(core.chemistry.tick)-initial
            result.setdefault('training',[]).append({k:v for k,v in report.items()if isinstance(v,(int,float)) and ('delta_norm'in k or 'spiking_updates'in k)})
            result['status']='training';save();print('wave',seed,wave+1,result['train_ticks'],flush=True)
        frozen=capture_native_checkpoint(core);result['frozen']=frozen.state['runtime_sha256']
        # Pure observation wrapper: no replacement of inputs, poles, scores or
        # output. Use actual method and return exact same objects.
        records=[];C=type(core);original=C.compute_clause_attractor_poles
        @wraps(original)
        def observed(self,prompt,*args,**kwargs):
            poles=original(self,prompt,*args,**kwargs)
            if self is core:
                records.append(dict(prompt=prompt,selected_indices=list(self.last_selected_ca3_pole_indices),pole_pins=[sha(p.detach().cpu().contiguous().numpy().tobytes()) for p in poles]))
            return poles
        def probe(rows,family):
            cases=[GenerationCase(r['key'],family,r['prompt'],(r['answer'],))for r in rows]
            return run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=5000,max_seconds=420.,release_adaptation=False)
        C.compute_clause_attractor_poles=observed
        try:
            singles=probe(train,'single');assert capture_native_checkpoint(core)==frozen
            result['single']=singles;result['single_poleref']=list(records);records.clear()
            successful={r['case_id'] for r in singles['rows']if r['completed_correct'] and r['native_surface_verified'] and r['learned_eos']}
            result['acquired_single']=len(successful);result['eligible_joint_cases']=sum(set(r['roles'])<=successful for r in joints)
            result['status']='singles';save();print('single',seed,len(successful),'eligible',result['eligible_joint_cases'],flush=True)
            test=probe(joints,'joint_untrained');assert capture_native_checkpoint(core)==frozen
            result['joint']=test;result['joint_poleref']=list(records)
            result['native_joint_eligible_exact']=sum(r['completed_correct']for r in test['rows']if set(next(d['roles']for d in joints if d['key']==r['case_id']))<=successful)
            lookup={r['key']:r for r in train}
            readbacks=[]
            for d in joints:
                if not set(d['roles'])<=successful:continue
                pair=[lookup[k]for k in d['roles']]
                # Strong equal-opportunity reset control and intact wrong role
                # from an actually acquired different source category.
                wrong=next((r for r in train if r['key'] in successful and r['role']==pair[1]['role'] and r['code']!=pair[1]['code']),None)
                if wrong is None:continue
                controls={'continuous':(pair,True),'reset':(pair,False),'wrong':([pair[0],wrong],True)}
                order=list(controls);random.Random(seed+int(sha(d['key'])[:8],16)).shuffle(order)
                outcomes={}
                for name in order:
                    chosen,continuous=controls[name]
                    evidence=readback(core,tuple(r['prompt']for r in chosen),max_decisions=4,continuous=continuous)
                    assert capture_native_checkpoint(core)==frozen
                    actual=[r['observed_output']for r in evidence['rows']]
                    correct=evidence['all_parts_completed'] and actual==[r['answer']for r in pair]
                    outcomes[name]=dict(evidence=evidence,correct_original_pair=correct)
                readbacks.append(dict(key=d['key'],roles=d['roles'],wrong_role=wrong['key'],outcomes=outcomes))
                result['ordered_readbacks']=readbacks;result['status']='readback';save();print('readback',d['key'],{k:v['correct_original_pair']for k,v in outcomes.items()},flush=True)

            result.update(status='complete',wall_seconds=time.monotonic()-begun,rollback_exact=True,phase_summary={k:sum(r['phase'] == k for r in phase_receipts) for k in (True,False)});save()
            print('joint',seed,test['completed_correct'],result['native_joint_eligible_exact'],flush=True)
        finally:C.compute_clause_attractor_poles=original
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-begun);save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=('stock','phase_split','shared_half'),default='stock');a=p.parse_args()
    run(a.seed,a.assets.resolve(),a.source.resolve(),a.out.resolve(),a.mode)
