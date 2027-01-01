"""Small opt-in native joint learning gate: physical microbursts, actual
release reserve and same-owner source-CAL retention, atomic rollback of a
refused burst. No chemistry reset, no extra reward/teacher token or forced
EOS in inference. Experimental single-owner safety, not a production policy.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair,hasharray
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .wave23_ordered_skills import prepare,text,CAL_FORM,bank_capture
from .wave23_ordered_path import scoped as path_scope
from .wave23_joint_recovery import phys

def release(p):return min(a/(1+(b/.35)**2)for a,b in zip(p['zone_atp'],p['zone_ado'],strict=True))

def run(seed,assets,out,deadline):
    req(seed==11839,'fresh same source initialization, no owner replay claim')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train,code,states,words,combined,prov=prepare(seed,assets);cfg,shape,modules=PROFILES['fullwindow_bank']
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    d=dict(seed=seed,status='training',source=prov,scope='paced_native_joint_credit_research',train_ticks=0,bursts=[])
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);d['pristine']=data_sha256(core.export_runtime_state())
        tick=int(core.chemistry.tick);rec=[]
        with phase_scope('phase_split',seed+291,[]):
            with source_scope(core,code,'bound',None,rec):
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[train[i]for _ in range(2)for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue23-pace-single',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    d['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,d['train_ticks'],flush=True)
            pin=data_sha256(core.export_runtime_state());cal_rec=[];cases=[GenerationCase(r['key'],'cal_single',text(r['visible'],CAL_FORM),(r['answer'],))for r in train]
            with source_scope(core,code,'bound',None,cal_rec):cal=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==pin,'same acquired owner after CAL')
            d['cal']=cal;bank,audit=bank_capture(core,code,train,rec,cal,cal_rec);d['bank_audit']=audit;save()
            donors={j:[(k,v)for k,v in bank.items()if states[k]==j]for j in range(3)}
            if not all(donors.values()):d['status']='source_skill_gate_refused';save();return
            for r in train:
                k=r['visible'];j=states[k]
                if k in bank:continue
                q=code[text(k,CAL_FORM)][0];opts=[]
                for dk,v in donors[j]:
                    y=v[0].detach().cpu().numpy().reshape(64);opts.append((float(q@y/np.linalg.norm(y)),v[1],dk,v))
                opts.sort(key=lambda t:(-t[0],t[1],t[2]))
                if len(opts)>1 and abs(opts[0][0]-opts[1][0])<1e-8 and opts[0][1]!=opts[1][1]:continue
                bank[k]=opts[0][-1]
            good=lambda r:all(k in bank for k in r['keys'])and bank[r['keys'][0]][1]!=bank[r['keys'][1]][1]
            groups={j:sorted([r for r in combined if r['keys'][0][2]!=2 and r['states'][1]==(r['states'][0]+2)%3 and r['states'][0]==j and good(r)],key=lambda r:r['key'])for j in range(3)}
            if min(map(len,groups.values()))<1:d['status']='pair_gate_refused';save();return
            known={r['case_id']for r in cal['rows']if r['completed_correct']};selection=[sorted([r for r in train if r['key']in known and states[r['visible']]==j],key=lambda r:r['key'])[0]for j in range(3)]
            guard=[GenerationCase(r['key'],'predeclared_cal_guard',text(r['visible'],CAL_FORM),(r['answer'],))for r in selection]
            base=phys(core);floor=.98*release(base);d['pre_joint_phys']=base;d['guard_ids']=[r.case_id for r in guard];d['release_floor']=floor;d['bank_size']=len(bank);save()
            seen=set()
            for b in range(8):
                if time.time()+90>deadline:d['status']='deadline_partial';break
                snap=core.export_runtime_state();before=data_sha256(snap);torchstate=torch.random.get_rng_state().clone();py=random.getstate();npstate=np.random.get_state()
                ca3=hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())
                batch=[groups[j][b%len(groups[j])]for j in range(3)];t=int(core.chemistry.tick)
                with path_scope(core,code,bank,'weighted',[]):
                    pairs=[TokenizedDialogPair('blue23-paced-balanced-joint',core.encode_text(r['prompt']),core.encode_text(r['expected']))for r in batch]
                    w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=b+4,training_modules=('spiking',))
                entry=dict(burst=b,keys=[r['key']for r in batch],ticks=int(core.chemistry.tick)-t,phys=phys(core),dose=float(w.get('spiking_readout_applied_delta_norm_sum',0.)))
                req(hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())==ca3,'no CA3 write during paced credit')
                learned=data_sha256(core.export_runtime_state())
                with source_scope(core,code,'bound',None,[]):g=run_native_generation_probe(core,guard,max_tokens=3,max_physical_ticks=15000,max_seconds=120.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==learned,'frozen learned owner guard')
                accept=g['completed_correct']==len(guard) and release(entry['phys'])>=floor
                entry.update(guard=g,accepted=accept,release=release(entry['phys']));d['bursts'].append(entry);save();print('burst',b,'guard',g['completed_correct'],'release',entry['release'],'accept',accept,flush=True)
                if not accept:
                    core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(torchstate);random.setstate(py);np.random.set_state(npstate)
                    req(data_sha256(core.export_runtime_state())==before,'atomic rejected native burst rollback')
                    entry['rollback_exact']=True;save();break
                seen.update(entry['keys'])
            learned=data_sha256(core.export_runtime_state())
            with source_scope(core,code,'bound',None,[]):ret=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=300.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==learned,'frozen paced owner retention');d['retention']=ret;d['retained']=sum(r['completed_correct']for r in ret['rows']if r['case_id']in known);d['old_correct']=len(known);save()
            if seen:
                test=[GenerationCase(r['key'],'train_pair'if r['key']in seen else 'held_reverse'if r['states'][1]==(r['states'][0]+1)%3 else 'unseen_cyclic',r['prompt'],(r['expected'],))for r in combined if good(r)]
                with path_scope(core,code,bank,'weighted',[]):post=run_native_generation_probe(core,test,max_tokens=4,max_physical_ticks=15000,max_seconds=300.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==learned,'fixed accepted native owner')
                d['joint']=post
            if d['status']!='deadline_partial':d['status']='complete'
            d['accepted_lessons']=sum(len(s['keys'])for s in d['bursts']if s['accepted']);d['total_actual_ticks']=d['train_ticks']+cal['physical_ticks']+sum(s['ticks']+s['guard']['physical_ticks']for s in d['bursts'])+d['retention']['physical_ticks']+d.get('joint',{}).get('physical_ticks',0);save()
    except BaseException as e:d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.deadline)
