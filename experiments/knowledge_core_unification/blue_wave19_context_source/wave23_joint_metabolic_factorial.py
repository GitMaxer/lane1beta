"""Fresh source-initialization reproduction: physiological axis factorial
after 24 native joint lessons. All controls at fixed learned W on one
disposable actual owner. Restore measured pre-joint adenosine versus energy
axes separately or jointly; separate global versus zonal controls; native
64-tick blank rest with actual clock and W check. No runtime policy."""
import argparse,contextlib,json,random,time
from pathlib import Path
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair,hasharray
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .wave23_ordered_skills import prepare,text,CAL_FORM,bank_capture
from .wave23_ordered_path import scoped as path_scope

def phys(core):
    c=core.chemistry
    off=[];intr={}
    for col in core.moe_cortex.columns:
        p=col.pyr
        if hasattr(p,'theta')and hasattr(p,'theta_base'):off+=((p.theta-p.theta_base).detach().float().cpu().reshape(-1).tolist())
        for name in ('ca','ado_i','energy','v_s','refr'):
            if hasattr(p,name)and isinstance(getattr(p,name),torch.Tensor):intr.setdefault(name,[]).extend(getattr(p,name).detach().float().cpu().reshape(-1).tolist())
    return dict(tick=int(c.tick),phase=str(c.phase),awake=bool(c.is_awake),global_state={k:float(v)for k,v in vars(c.s).items()if isinstance(v,(int,float))},zone_atp=c.zone_atp.tolist(),zone_ado=c.zone_ado.tolist(),zone_load=c.zone_load.tolist(),theta_offset_mean=float(np.mean(np.abs(off)))if off else None,theta_offset_max=float(np.max(np.abs(off)))if off else None,intracellular={k:dict(mean=float(np.mean(v)),max=float(np.max(v)),min=float(np.min(v)))for k,v in intr.items()if v})

@contextlib.contextmanager
def metabolic_restore(core,pre,mode,receipts):
    T=type(core);orig=T.pure_neural_generate_response
    @wraps(orig)
    def generate(self,*a,**kw):
        if self is core and mode!='stock':
            c=self.chemistry;before=phys(self);axis=[]
            if mode in ('ado','both','zone_ado'):
                c.zone_ado.copy_(torch.as_tensor(pre['zone_ado'],dtype=c.zone_ado.dtype,device=c.zone_ado.device));axis.append('zone_ado')
            if mode in ('ado','both','global_ado'):
                c.s.ado=pre['global_state']['ado'];axis.append('global_ado')
            if mode in ('energy','both','zone_atp'):
                c.zone_atp.copy_(torch.as_tensor(pre['zone_atp'],dtype=c.zone_atp.dtype,device=c.zone_atp.device));axis.append('zone_atp')
            if mode in ('energy','both','global_lactate'):
                c.s.lactate=pre['global_state']['lactate'];axis.append('global_lactate')
            if mode=='rest64':
                w=hasharray(self.spiking_language_loop.w_projector.detach().cpu().numpy());h=hasharray(self.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())
                for _ in range(8):self.step(dt_ms=8.)
                req(hasharray(self.spiking_language_loop.w_projector.detach().cpu().numpy())==w and hasharray(self.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())==h,'exact W and CA3 after actual blank rest')
            after=phys(self)
            if mode=='rest64':req(after['tick']-before['tick']==64,'actual 64 physical rest ticks')
            else:req(after['tick']==before['tick']and after['phase']==before['phase'],'fixed clock and phase at axis counterfactual')
            receipts.append(dict(mode=mode,axes=axis,before=before,after=after))
        return orig(self,*a,**kw)
    T.pure_neural_generate_response=generate
    try:yield
    finally:T.pure_neural_generate_response=orig

def run(seed,assets,out,deadline):
    req(seed==11839,'fresh reproduction of earlier initialization only; not same prior owner')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train,code,states,words,combined,prov=prepare(seed,assets)
    cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    d=dict(seed=seed,status='training',source=prov,scope='fresh_owner_joint_metabolic_axis_factorial',train_ticks=0,stages=[],weights=[])
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(out)
    save()
    try:
        for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);d['pristine']=data_sha256(core.export_runtime_state())
        rec=[];tick=int(core.chemistry.tick)
        with phase_scope('phase_split',seed+291,[]):
            with source_scope(core,code,'bound',None,rec):
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[train[i]for _ in range(2)for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue23-recovery-single',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    rep=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    d['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,d['train_ticks'],flush=True)
            pin=data_sha256(core.export_runtime_state());d['single_pin']=pin
            cal_cases=[GenerationCase(r['key'],'cal_single',text(r['visible'],CAL_FORM),(r['answer'],))for r in train];cal_rec=[]
            with source_scope(core,code,'bound',None,cal_rec):cal=run_native_generation_probe(core,cal_cases,max_tokens=3,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==pin,'same native CAL owner')
            d['cal']=cal;bank,audit=bank_capture(core,code,train,rec,cal,cal_rec);d['bank_audit']=audit;save()
            donors={j:[(k,v)for k,v in bank.items()if states[k]==j]for j in range(3)}
            d['donors']={j:len(v)for j,v in donors.items()}
            if not all(donors.values()):d['status']='source_skill_gate_refused';save();return
            # Same source-compatible historical skill bank for all pairs, no
            # target ID and same current independent HKB posterior.
            for r in train:
                k=r['visible'];j=states[k]
                if k in bank:continue
                z=code[text(k,CAL_FORM)][0];opts=[]
                for dk,v in donors[j]:
                    y=v[0].detach().cpu().numpy().reshape(64);opts.append((float(z@y/np.linalg.norm(y)),v[1],dk,v))
                opts.sort(key=lambda t:(-t[0],t[1],t[2]))
                if len(opts)>1 and abs(opts[0][0]-opts[1][0])<1e-8 and opts[0][1]!=opts[1][1]:continue
                bank[k]=opts[0][-1]
            good=lambda r:all(k in bank for k in r['keys'])and bank[r['keys'][0]][1]!=bank[r['keys'][1]][1]
            chosen=[r for r in combined if r['keys'][0][2]!=2 and r['states'][1]==(r['states'][0]+2)%3 and good(r)]
            groups={j:sorted([r for r in chosen if r['states'][0]==j],key=lambda r:r['key'])for j in range(3)};n=min(map(len,groups.values()))
            if n==0:d['status']='pair_source_gate_refused';save();return
            chosen=[r for j in range(3)for r in groups[j][:n]]
            pre=phys(core);d['pre_joint_physiology']=pre;d['training_pair_ids']=[r['key']for r in chosen];d['source_compatible_bank']=len(bank);save()
            # CAL-only representative singles: every state with a demonstrated
            # acquired output, two per class when available. Independent
            # reversed joint compositions are not used in training.
            known={r['case_id']for r in cal['rows']if r['completed_correct']}
            selected=[r for j in range(3)for r in sorted([r for r in train if r['key']in known and states[r['visible']]==j],key=lambda x:x['key'])[:2]]
            singles=[GenerationCase(r['key'],'single_retention',text(r['visible'],CAL_FORM),(r['answer'],))for r in selected]
            held=[r for r in combined if r['states'][1]==(r['states'][0]+1)%3 and good(r)][:3]
            joints=[GenerationCase(r['key'],'joint_reversal',r['prompt'],(r['expected'],))for r in held]
            def evaluate(mode,learned):
                extra=1 if mode=='extra_window'else 0;release=mode=='theta_release';meta=[]
                with metabolic_restore(core,pre,mode,meta),source_scope(core,code,'bound',None,[]):
                    S=run_native_generation_probe(core,singles,max_tokens=3,max_physical_ticks=15000,max_seconds=300.,release_adaptation=release,mesh_recovery_extra_windows=extra)
                req(data_sha256(core.export_runtime_state())==learned,'same learned owner after single recovery')
                with metabolic_restore(core,pre,mode,meta),path_scope(core,code,bank,'weighted',[]):
                    J=run_native_generation_probe(core,joints,max_tokens=4,max_physical_ticks=15000,max_seconds=300.,release_adaptation=release,mesh_recovery_extra_windows=extra)
                req(data_sha256(core.export_runtime_state())==learned,'same learned owner after joint recovery')
                return dict(single=S,joint=J,metabolic_receipts=meta)
            d['pre_joint']=evaluate('stock',pin);save()
            ca3=hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())
            for wave in range(1):
                stage=dict(wave=wave+1,arms={},train_ticks=0);d['stages'].append(stage);begin=int(core.chemistry.tick)
                with path_scope(core,code,bank,'weighted',[]):
                    rng=np.random.default_rng(seed+900+wave);schedule=[chosen[i]for _ in range(4)for i in rng.permutation(len(chosen))]
                    pairs=[TokenizedDialogPair('blue23-recovery-joint',core.encode_text(r['prompt']),core.encode_text(r['expected']))for r in schedule]
                    rep=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+4,training_modules=('spiking',))
                stage['train_ticks']=int(core.chemistry.tick)-begin;stage['weights']={k:v for k,v in rep.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)}
                req(hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())==ca3,'spiking-only joint training excludes CA3 changes')
                learned=data_sha256(core.export_runtime_state());stage['learned_pin']=learned;stage['physiology']=phys(core);save()
                for mode in ('stock','ado','energy','both','global_ado','zone_ado','global_lactate','zone_atp','rest64'):
                    if time.time()+60>deadline:d['status']='deadline_partial';save();return
                    stage['arms'][mode]=evaluate(mode,learned);save();print('joint',wave+1,mode,stage['arms'][mode]['single']['completed_correct'],stage['arms'][mode]['single']['learned_eos'],stage['arms'][mode]['joint']['completed_correct'],flush=True)
            d['status']='complete';save()
    except BaseException as e:d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.deadline)
