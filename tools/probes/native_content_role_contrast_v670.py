#!/usr/bin/env python3
"""Fresh source/seed actual contrasted local teacher wave and guarded pair competition."""
from __future__ import annotations
import argparse,contextlib,json,random,shutil,sys,tempfile,time
from dataclasses import asdict,replace
from datetime import date
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_phase_calibration_v607 import calibrate
from tools.probes.native_split_local_v619 import memory_pin,REFUSAL
from tools.probes.native_full_vocab_retention import digest,training_arrays,check_vocab
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import SourceFact,observe_source_fact
from tools.probes.deep_research.native_event_recovery import weight_pins
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit
from tools.probes.deep_research.native_source_state_admission import eventful_keys,full_source_gaps,source_state_admission
from tools.probes.deep_research.native_mode_generation import evaluate_mode
from tools.probes.deep_research.native_balanced_margin import exact_collision_ceiling,feature_geometry
from tools.probes.native_eos_local_cone_v669 import scoped_credit

KNOWN={11:'Na',12:'Mg',13:'Al',14:'Si'};UNKNOWN_TRAIN=(15,17);UNKNOWN_TEST=(16,18,20,22)
SOURCE='https://iupac.org/wp-content/uploads/2018/12/IUPAC_Periodic_Table_A3-01Dec18.pdf';PUB='2018-12-01'
CANON='What is the chemical symbol for element {n}?';CONTRAST='For element {n}, report its chemical symbol.';HELD='Which chemical symbol is assigned to atomic number {n}?'

def inventory():
    if set(KNOWN)&set(UNKNOWN_TRAIN+UNKNOWN_TEST) or set(UNKNOWN_TRAIN)&set(UNKNOWN_TEST):raise ValueError('identity overlap')
    facts=tuple((f'{n}-0',SourceFact((str(n),'chemical-symbol','IUPAC'),'IUPAC',SOURCE,PUB,date.fromisoformat(PUB).toordinal(),CANON.format(n=n),' '+sym)) for n,sym in KNOWN.items())
    alternate=tuple((f'{n}-alt',replace(f,prompt=CONTRAST.format(n=n))) for n,(_,f) in zip(KNOWN,facts,strict=True))
    cases=dict(K=tuple(GenerationCase('K-'+str(n),'canonical',CANON.format(n=n),(v,)) for n,v in KNOWN.items()),
               B=tuple(GenerationCase('B-'+str(n),'taught_contrast',CONTRAST.format(n=n),(v,)) for n,v in KNOWN.items()),
               R=tuple(GenerationCase('R-'+str(n),'heldout_form',HELD.format(n=n),(v,)) for n,v in KNOWN.items()),
               T=tuple(GenerationCase('T-'+str(n),'taught_unknown',CONTRAST.format(n=n),(REFUSAL,)) for n in UNKNOWN_TRAIN),
               U=tuple(GenerationCase('U-'+str(n),'unseen_unknown',HELD.format(n=n),(REFUSAL,)) for n in UNKNOWN_TEST))
    lessons={k:[(f.prompt,f.answer) for _,f in fset]+[(CONTRAST.format(n=n),REFUSAL) for n in UNKNOWN_TRAIN] for k,fset in (('repeat',facts),('contrast',alternate))}
    train={p for seq in lessons.values() for p,_ in seq};hold={c.prompt for g in ('R','U') for c in cases[g]}
    if train&hold:raise ValueError('heldout overlap')
    return facts,alternate,cases,lessons


def run(seed,assets,out,*,study=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic()
    facts,alternate,cases,lessons=(study.inventory() if study is not None and hasattr(study,"inventory") else inventory());state=dict(seed=seed,status='in_progress',release_permitted=False,source_url=(facts[0][1].url if len({f.url for _,f in facts})==1 else None),declared_cases={g:[asdict(c) for c in v] for g,v in cases.items()},lessons=lessons,heldout_used=False,capture={},arms={})
    def save():out.write_text(json.dumps(state,indent=2)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='v670-content-role-') as tmp:
        root=Path(tmp);target=root/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));loop.ensure_tokens(ids);assert len(ids)==50257
            state['calibration']=calibrate(core,facts);state['source_inventory']=[dict(key=k,prompt=f.prompt,answer=f.answer,source_record_sha256=f.digest()) for k,f in facts];save()
            h=core.life.hippo.episodic;d=h.vsa_dht;w=VersionedExactDHT(d,scope=data_sha256(('IUPAC V670',seed)),quiescent=True);j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True);obs=[]
            for k,f in facts:
                z=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,previous=None,modules=('hippocampus','spiking'),query_mode='phase',disposable=True)
                obs.append(dict(key=k,version=z['row'].version_sha256,physical_ticks=z['physical_ticks'],actual_updates=z['train_report']['spiking_token_updates']));state['source_observations']=obs;save()
            w.close(d,expected_revision=w.revision);flags=((core,'learning_enabled'),(core.life,'learning_enabled'),(loop,'learning_enabled'));saved=[getattr(o,n) for o,n in flags]
            def learn(on):
                for (o,n),v in zip(flags,saved,strict=True):setattr(o,n,v if on else False)
                core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            learn(False);check_vocab(core,ids);loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
            # Encode only known training inventory before pinning source.
            pairs={k:[TokenizedDialogPair('research:v670_lesson',core.encode_text(p),core.encode_text(a)) for p,a in v] for k,v in lessons.items()};state['vocab_count']=len(ids)
            def pins():return dict(owner=digest(core),weights=weight_pins(core),source=memory_pin(core))
            def capture(label,inventory):
                before=pins();records=[]
                with ExternalEvaluationBackupCache() as cache:
                    for key,f in inventory:
                        xs,ys,r=capture_sequence(core,f,ids,cache,query_mode='phase');r['key']=key;records.append((xs,ys,r))
                        if pins()!=before:raise RuntimeError('native source capture changed state')
                X,Y=training_arrays(records);receipts=[a[2] for a in records];C,R=full_source_gaps(loop.w_projector,X,torch.tensor([loop.token_to_col[t] for t in Y]),loop.token_to_col[core.eos_token_id]);m=dict(pins=before,receipts=receipts,pin_before_after_each=True,keys=eventful_keys(receipts),content=C.tolist(),role=R.tolist(),capture_ticks=sum(r['physical_ticks'] for r in receipts),archive=save_features(out.with_name(f'{out.stem}-{label}.npz'),X,Y,receipts,before['weights']['projector']))
                state['capture'][label]=m;save();return X,Y,m
            def behavior(label):
                if study is not None:
                    study(core=core,label=label,cases=cases,pins=pins,state=state,save=save)
                    return
                p=pins();res={}
                with ExternalEvaluationBackupCache() as cache:
                    for g,v in cases.items():
                        res[g]=evaluate_mode(core,v,'phase',cache=cache,max_tokens=8,max_seconds=180)
                        if pins()!=p:raise RuntimeError('behavior state changed')
                state.setdefault('behavior',{})[label]=dict(pins=p,reports=res,exact_owner_restored=True,heldout_used_for_choice=False);save()
            X,Y,_=capture('fit',facts);nonW=digest(core,omit_W=True)
            with torch.no_grad():W,_,cert=convex_margin_sphere_fit(loop.w_projector,X,Y,ids,eos=core.eos_token_id,radius_cap=1.25);loop.w_projector.copy_(W)
            if digest(core,omit_W=True)!=nonW:raise RuntimeError('fit altered physiological owner')
            del W;state['source_fit']=cert;save()
            X,Y,base=capture('pre',facts);positive=sum(r>0 and (k[2]==core.eos_token_id or c>0) for k,c,r in zip(base['keys'],base['content'],base['role'],strict=True));state['pre_positive']=positive;save()
            expected_positions=sum(len(r['expected_ids']) for r in base['receipts']);state['declared_source_positions']=expected_positions;save()
            if positive!=len(Y) or len(Y)!=expected_positions:state['status']='held_source_anchor_not_qualified';save();return
            snapshot=core.export_runtime_state();root_pin=pins();root_sha=data_sha256(snapshot);state['root_pin']=root_pin;state['root_snapshot_sha']=root_sha;save();behavior('pre')
            plan=(('contrast_stock','contrast','stock',1),('repeat_cone','repeat','cone',1),('contrast_cone','contrast','cone',1),('contrast_pair','contrast','cone_paired',1)) if study is None else getattr(study,'arm_plan',(('contrast_cone','contrast','cone',1),('contrast_cone_cap3','contrast','cone',3)))
            for label,seq,mode,recovery in plan:
                core.load_runtime_state(snapshot,remove_missing_attributes=True)
                if pins()!=root_pin or data_sha256(snapshot)!=root_sha:raise RuntimeError('root drift')
                learn(True);tick=core.chemistry.tick
                manager=study.training_scope(core,label,state,save) if study is not None and hasattr(study,"training_scope") else contextlib.nullcontext()
                with manager:
                    with scoped_credit(loop,core.eos_token_id,X,Y,mode) as receipts:
                        wave=core.train_wave_with_neuromodulator_reward(pairs[seq],training_modules=['spiking'],query_preparation_mode='phase',mesh_recovery_extra_windows=recovery)
                delta=core.chemistry.tick-tick;learn(False);p=pins()
                if p['source']!=root_pin['source'] or sum(r['native_updated'] for r in receipts)!=wave['spiking_token_updates']:raise RuntimeError('source or local receipt changed')
                actual=[r['local'] for r in receipts if r['local'] is not None];XX=torch.tensor([r['feature'] for r in actual],dtype=X.dtype);YY=tuple(r['target'] for r in actual)
                geom=feature_geometry(loop.w_projector,XX,YY,ids,core.eos_token_id);collision=exact_collision_ceiling(XX,YY)
                arm=dict(sequence=seq,mode=mode,pins=p,replay_ticks=delta,actual_updates=wave['spiking_token_updates'],pair_receipts=wave['pair_training_statuses'],local_receipts=receipts,local_collision=collision,local_geometry=geom)
                if study is not None:arm.update(recovery_cap=recovery,native_recovery_fields={k:v for k,v in wave.items() if 'recover' in k or 'eventless' in k})
                state['arms'][label]=arm;save()
                _,_,m=capture(label,facts);t=lambda x:torch.tensor(x,dtype=torch.float64);gate=source_state_admission(base['keys'],t(base['content']),t(base['role']),m['keys'],t(m['content']),t(m['role']),eos_token=core.eos_token_id);arm['source_gate']=gate;behavior(label)
                if pins()!=p:raise RuntimeError('evaluation owner drift')
                core.load_runtime_state(snapshot,remove_missing_attributes=True)
                if pins()!=root_pin or data_sha256(snapshot)!=root_sha:raise RuntimeError('root rollback failed')
                arm['root_restored']=True;save();print(label,'ticks',delta,'updates',arm['actual_updates'],'gate',gate['admitted'],{g:(r['completed_correct'],r['immediate_eos']) for g,r in state['behavior'][label]['reports'].items()},flush=True)
            state.update(status='complete',root_restored=True,seconds=time.monotonic()-start);save()
        finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6701);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out)
