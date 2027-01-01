"""Fresh actual current pilot, locked prior propensity only nominates zones."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y584.resources import state,install_load_observer,transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y590.plan import append_current
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y605.score import EVENT_LOCK
from experiments.knowledge_core_unification.yellow.y606.event_rank import Predictor,choose_event,prediction_material
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,label
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from experiments.knowledge_core_unification.yellow.y601.rank import rank
from experiments.knowledge_core_unification.yellow.y602.bind import proposals,bind_actual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y609.policy import proposal,update,DIM
SEEDS=(28641,28643,28647);CHECKPOINTS=tuple(range(128,353,32));HISTORY=CHECKPOINTS[-1];LL=tuple(LocalLimits() for _ in range(4))

def run(seed,assets,directory,cal_path,lock_path,event_lock_path):
    lock=json.loads(lock_path.read_text());evlock=json.loads(event_lock_path.read_text());seal,rw,rb,ew,eb=calibrate(cal_path,lock);assert digest(seal)==digest(evlock) and seal['seal']==EVENT_LOCK;predictor=Predictor(rw,rb,ew)
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
    f=directory/f'{seed}.json';d=dict(seed=seed,status='running',physical_ticks=0,preview_ticks=0,cal_seal=LOCK,event_cal_seal=EVENT_LOCK,arms={});history_file=directory/f'{seed}.history.jsonl'
    def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
    try:
        t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
        core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
        assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2 and getattr(core,'external_sleep_phase_fn',None) is None
        trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);wt=learned(core);cfg=asdict(core.chemistry.physiology_cfg);initial=chemistry(core)
        w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload;g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cs,p=build(q,m,g,trees,budget_multiple=1.)
        d.update(initial_chemistry=initial,initial_resource=state(core),initial_clock=clocks(core),weight=wt,source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,geometry=asdict(g),plan=asdict(p),phys_cfg=cfg,trees=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees]);save()
        x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['history_ticks']=0
        base=dict(d);theta=np.zeros(DIM);progress=[];observed=0;total_committed=d['physical_ticks'];total_speculative=0
        history_path=history_file
        with history_path.open('w') as stream:
            for i in range(HISTORY):
                pre=state(core)
                if not all(safety(chemistry(core))):break
                pr0=predictor.predict(pre);ctx,rows=install_load_observer(core)
                with ctx:o=core.life.tick(core,x,hippocampal_learning_override=False)
                post=state(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and len(rows)==1
                rw=transition(pre,post,rows[0],dict(tick=post['tick'],scope='actual_source_free_history'),ff[0]);dt=core.chemistry.last_inputs['dt_ms'];err=pools(pre,post,dt,cfg);ev=events(ff[0],ff[0]['tick'],4,2);predictor.advance(pr0,ff[0]['active'],ev)
                stream.write(json.dumps(dict(pre=pre,post=post,resource=rw,frame=ff[0],dt=dt,pool_error=err,prediction_sha=digest(prediction_material(pr0))),separators=(',',':'),allow_nan=False)+'\n');stream.flush()
                total_committed+=1;observed+=1
                if i+1 not in CHECKPOINTS:continue
                pd=directory/f'{seed}_t{i+1}';pd.mkdir()
                ph=pd/f'{seed}.history.jsonl';ph.write_bytes(history_path.read_bytes())
                panel_d=dict(base,history_ticks=i+1,physical_ticks=base['physical_ticks']+i+1,arms={},preview_ticks=0)
                next_theta=panel(core,q,m,trees,cs,p,g,predictor,theta,before,wt,x,seed,pd,ph,panel_d)
                if next_theta is not None:theta=next_theta
                z=json.loads((pd/f'{seed}.json').read_text());committed=z['physical_ticks']-base['physical_ticks']-(i+1);speculative=z['preview_ticks'];total_committed+=committed;total_speculative+=speculative
                progress.append(dict(slot=i+1,raw_sha=sha256((pd/f'{seed}.json').read_bytes()).hexdigest(),committed=committed,speculative=speculative,admission=z['admission']))
                d.update(physical_ticks=total_committed,preview_ticks=total_speculative,history_ticks=i+1,panels=progress);save()
                if not all(safety(chemistry(core))):break
        assert learned(core)==wt and q.validate(m).payload==before
        d.update(status='complete',physical_ticks=total_committed,preview_ticks=total_speculative,history_ticks=observed,panels=progress,theta_sha=digest(theta.tolist()),history_sha=sha256(history_path.read_bytes()).hexdigest());save()
    except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()

def panel(core,q,m,trees,cs,p,g,predictor,theta,before,wt,x,seed,directory,history_file,d):
    f=directory/f'{seed}.json'
    def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
    assert learned(core)==wt and q.validate(m).payload==before
    d['history_sha']=sha256(history_file.read_bytes()).hexdigest();d['rest_clock']=clocks(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();save()
    if not all(safety(chemistry(core))):d.update(status='complete',admission='natural_boundary_before_nomination');save();return None
    with core.evaluation_context():
        cur=scope_state(core,q,m);ch=chemistry(core);safe=safety(ch);l=begin(q,m,clocks(core)[0],p.budget,p.scale);s0=start(p,l.start_tick);cand=proposals(q,m,l,trees,safe);pr0=predictor.predict(cur['resource']);pg=pr0['route'];pm=pr0['markov']
        if not cand:d.update(status='complete',admission='no_nominal_proposal');save();return None
        orig=g.facet_zone[cand[0]['requested'][0]];picks=dict(event=choose_event(pr0['event_marginal'],cand,safe),gibbs=rank(pg,cand,safe),markov=rank(pm,cand,safe),original=next((v for v in cand if v['zone']==orig),None),minimum_mass=min(cand,key=lambda v:(v['current_mass_units'],v['zone'])))
        d.update(admission='current_panel',current_scope=cur,nominal_proposals=cand,picks={k:None if v is None else v['zone'] for k,v in picks.items()},prediction_sha=digest(prediction_material(pr0)),rank_seal=digest([cur['root_sha'],cand,{k:None if v is None else v['zone'] for k,v in picks.items()},prediction_material(pr0)]));save()
        # Decisions are sealed before the independently observed native stock shadow.
        u=float(np.random.default_rng(seed+100000+int(d['history_ticks'])).random())
        a,record=proposal(cand,cur['resource'],predictor,pr0,theta,u);frozen,frozen_record=proposal(cand,cur['resource'],predictor,pr0,np.zeros(DIM),u)
        d['g_proposal']=dict(adaptive=a,frozen=frozen,u=u,record=record,frozen_record=frozen_record,pre_theta_sha=digest(theta.tolist()),seal=digest([d['rank_seal'],a,frozen,u,record,frozen_record,digest(theta.tolist())]))
        save()
        life=core.life;snap=life.export_tick_snapshot(core);baseline=core.export_runtime_state();assert data_sha256(snap)==cur['root_sha'];counter=dict(shadow=0,stock_probe=0,active_preview=0,committed=0)
        def checkpoint(v):
            with (directory/f'{seed}.current.jsonl').open('a') as stream:stream.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
        def preview(cc,pp,ss,dec,phase,prepared=None,probe=False):
            scope=Scope(cur['owner_sha'],cur['root_sha'],dec['sha'],dec['tick'],4,'observed_current');assert scope_state(core,q,m)==cur
            try:ns,raw=execute_current(core,q,m,cc,pp,ss,x,dec,scope,phase,counter,checkpoint,prepared,probe,cur['resource'])
            finally:life.restore_tick_snapshot(core,snap);assert scope_state(core,q,m)==cur
            return dict(scope=asdict(scope),raw=raw,sha=digest(raw),restored=True,physical_authority=False)
        try:
            sh=preview(cs,p,s0,propose(p,s0,safe,(),'correct'),'shadow');d['shadow']=sh;active=tuple(sh['raw']['receipt']['frame']['active']);save()
            for c in cand:
                z=c['zone'];a=dict(zone=z,proposal_sha=digest(c),status='route_unavailable' if z not in active else 'screen_pending');d['arms'][str(z)]=a
                if z not in active:continue
                b=bind_actual(q,m,l,trees,safe,active,cur['owner_sha'],cur['root_sha'],c);cc,pp=b['codecs'],b['plan'];ss=start(pp,l.start_tick);dec=propose(pp,ss,safe,(z,),'correct');a.update(plan=asdict(pp),built_sha=b['sha']);stock=preview(cc,pp,ss,dec,'stock_probe',probe=True);a['stock_probe']=stock;scope=Scope(**stock['scope']);pr=prepare(scope,stock['raw']['stock_rows'],(z,),LL,SharedLimits(768,6144,0,'local'));a['prepared']=pr;save()
                if pr['status']!='prepared_full_conditional':a['status']='conditional_refused';continue
                n=pr['joint']['selected_units'];candidate=stock if n==0 else preview(cc,pp,ss,dec,'active_preview',prepared=pr);a['active_preview']=None if n==0 else candidate;raw=candidate['raw'];ok=bool(raw['receipt']['qualified'][z] and (n==0 or raw['joint_local_group']['verified']) and raw['actual_tonic_units']==n);a['status']='preview_refused' if not ok else 'preview_qualified';save()
                if not ok:continue
                assert scope_state(core,q,m)==cur;require_quiescent_prediction_credit(core.spiking_language_loop,'Y602 actual selected commit')
                ns,actual=execute_current(core,q,m,cc,pp,ss,x,dec,scope,'committed',counter,checkpoint,pr if n else None,n==0,cur['resource']);assert digest(actual)==candidate['sha']
                out=append_current(q,m,l,b,actual['receipt'],dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,action_sha=dec['sha']));values,seen=validate(q,m,out);assert int(seen.sum())==int(sum((q.packet.h()[i]>0).sum() for i in b['requested']));a.update(status='qualified_actual',committed=actual,observed=int(seen.sum()),error=float(np.max(abs(values[seen]-q.packet.h()[seen]))),spent=out.spent,tonic_units=n)
                core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert scope_state(core,q,m)==cur;save()
        finally:
            core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert scope_state(core,q,m)==cur
            d['physical_ticks']+=counter['committed'];d['preview_ticks']+=counter['shadow']+counter['stock_probe']+counter['active_preview'];d['counts']=counter;save()
    assert state_hash(core)==d['rest_sha'] and clocks(core)==tuple(d['rest_clock']) and rng_pin()==d['rest_rng'] and learned(core)==wt and q.validate(m).payload==before
    d['g_feedback']=dict(success=bool(d['arms'][str(d['g_proposal']['adaptive'])]['status']=='qualified_actual'),selected_zone=d['g_proposal']['adaptive'])
    theta2=update(theta,d['g_proposal']['record'],d['g_feedback']['success'])
    d['g_feedback']['post_theta_sha']=digest(theta2.tolist());d['status']='complete';save();print(seed,d['history_ticks'],d['picks'],d['g_proposal']['adaptive'],d['g_feedback']['success'],counter,flush=True);return theta2
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--cal',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--event-lock',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory,a.cal,a.lock,a.event_lock)
